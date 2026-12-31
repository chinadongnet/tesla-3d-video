"""
Tesla FSD v15 "Reality View" Photorealistic Renderer V2 (`src/fsd15_renderer_4dgs.py`):
  - Native 2560x1440 SSAA OpenGL Multi-Layer Street Manifold -> 1920x1080 Sub-Pixel Crispness
  - Single-Best-View 8K Difix-Super-Resolved Beijing 5-Story Brick Facades (`lat = 15.2m / 15.4m`, `253m` corridor)
  - Extended `2.34 cm/px` Shadow-Normalized Ground Orthophoto (`z = -15m .. +225m`)
  - Exact Triangulated Pedestrian Overpass (`z = 161.2m`) with Sidewalk Piers & Stair Ramps
  - Z-Occluded SegFormer-Masked Real-Camera Vehicle Textures (`u_face_flags`) + Street-Horizon IBL Clearcoat
  - Detail-Preserving Guided Frequency Compositing with NVIDIA Difix3D+ (`1280x720` Neural Harmonization + `1080p` SSAA Detail)
"""

import json
import math
import os
from typing import Dict, List, Optional, Tuple

import cv2
import moderngl
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from camera_rectify import RectifiedCameraRig
from fsd_renderer import (
    OBJ_VS,
    SHADOW_FS,
    SHADOW_VS,
    mat4_pos_yaw_scale,
    mat4_wheel_in_world,
)
from gs4d_rasterizer import (
    build_drone_camera_dict,
    rasterize_gaussians_cuda,
)
from gs4d_scene_engine import (
    query_4d_actors_at_frame,
)
from highpoly_traffic_assets import build_highpoly_traffic_assets
from orv_dashsplat_modules import (
    TemporalStabilizer3D,
    build_cam_pose_and_K,
    compute_observed_road_provenance_mask,
    merge_difix_lora_layers,
)
from real3d_mesh_renderer import (
    FACADE_VS,
)
from renderer_gl import mat4_look_at, mat4_perspective
from tesla_model import build_tesla_model


# =============================================================================
# 1. PHOTOREALISTIC BEIJING WINTER AFTERNOON SKY & STRATOCUMULUS CLOUD SHADER
# =============================================================================
SKY_VS = """
#version 330 core
in vec2 in_xy;
out vec2 v_ndc;
void main() {
    v_ndc = in_xy;
    gl_Position = vec4(in_xy, 0.9999, 1.0);
}
"""

SKY_FS = """
#version 330 core
in vec2 v_ndc;
out vec4 fragColor;

uniform vec3 u_r_w;
uniform vec3 u_d_w;
uniform vec3 u_f_w;
uniform float u_tan_half_x;
uniform float u_tan_half_y;
uniform vec3 u_fog_col;
uniform sampler2D u_sky_pano;
uniform float u_has_sky_pano;

float hash21(vec2 p) {
    p = fract(p * vec2(123.34, 456.21));
    p += dot(p, p + 45.32);
    return fract(p.x * p.y);
}

float noise2(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    float a = hash21(i);
    float b = hash21(i + vec2(1.0, 0.0));
    float c = hash21(i + vec2(0.0, 1.0));
    float d = hash21(i + vec2(1.0, 1.0));
    return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

float fbm(vec2 p) {
    float s = 0.0;
    float a = 0.5;
    for (int k = 0; k < 4; k++) {
        s += a * noise2(p);
        p = p * 2.03 + vec2(17.1, 31.7);
        a *= 0.5;
    }
    return s;
}

void main() {
    vec3 dir = normalize(u_f_w + (v_ndc.x * u_tan_half_x) * u_r_w + (-v_ndc.y * u_tan_half_y) * u_d_w);
    float elev = clamp(dir.y, -0.25, 0.85);

    vec3 sun_dir = normalize(vec3(-0.62, 0.26, 0.74));
    float sun_glow = pow(max(dot(dir, sun_dir), 0.0), 3.2);

    vec3 zenith_col = vec3(0.58, 0.66, 0.77);
    vec3 mid_sky = vec3(0.73, 0.77, 0.83) + vec3(0.08, 0.055, 0.02) * sun_glow;
    float t_up = smoothstep(0.0, 0.42, max(elev, 0.0));
    vec3 sky = mix(u_fog_col, mix(mid_sky, zenith_col, t_up), smoothstep(0.0, 0.13, max(elev, 0.0)));

    if (elev > 0.006) {
        vec2 uv_cld = dir.xz / (elev + 0.13) * 1.30;
        float cld = fbm(uv_cld);
        float cld_mask = smoothstep(0.40, 0.78, cld) * smoothstep(0.01, 0.15, elev);
        vec3 cld_col = vec3(0.87, 0.88, 0.90) + vec3(0.05, 0.035, 0.015) * sun_glow;
        sky = mix(sky, cld_col, cld_mask * 0.48);
    }

    if (u_has_sky_pano > 0.5) {
        // Sample real direction-indexed Beijing sky & far-avenue skyline panorama (`open-reality-view` SkyPanorama!)
        float az = atan(dir.x, dir.z);
        float el_rad = asin(clamp(dir.y, -1.0, 1.0));
        float u_p = fract(az / 6.2831853 + 0.5);
        float v_p = clamp((1.1170107 - el_rad) / 1.2217305, 0.002, 0.998);
        vec3 pano_c = texture(u_sky_pano, vec2(u_p, v_p)).rgb;
        float w_pano = smoothstep(-0.085, -0.010, el_rad) * (1.0 - 0.35 * smoothstep(0.45, 0.85, el_rad));
        sky = mix(sky, pano_c, w_pano * 0.82);
    }

    fragColor = vec4(clamp(sky, 0.0, 1.0), 1.0);
}
"""

# =============================================================================
# 2. EXTENDED 2.34cm/px CORRIDOR + WIDE GROUND ORTHOPHOTO + SIDEWALK CURB SHADER
# =============================================================================
ORTHO_DUAL_VS = """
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

ORTHO_DUAL_FS = """
#version 330 core
in vec3 v_wp;
in vec2 v_uv_wide;
out vec4 fragColor;

uniform sampler2D u_ortho_wide_rgb;
uniform sampler2D u_ortho_wide_a;
uniform sampler2D u_ortho_hd_rgba;
uniform float u_has_hd;
uniform vec4 u_hd_bounds; // (xmin, xmax, zmin, zmax)

uniform vec3 u_ego_pos;
uniform vec3 u_base_floor;
uniform vec3 u_fog_col;
uniform float u_fog_start;
uniform float u_fog_end;

float hash2(vec2 p) {
    return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453);
}

void main() {
    float gr = (hash2(floor(v_wp.xz * 20.0)) - 0.5) * 0.024;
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

    float dist = length(v_wp.xz - u_ego_pos.xz);
    float fog = smoothstep(u_fog_start, u_fog_end, dist);
    col = mix(col, u_fog_col, fog);
    fragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
}
"""

# =============================================================================
# 3. SINGLE-BEST-VIEW 8K FACADE + WEATHERED TAR ROOFTOP + PARAPET SHADER
# =============================================================================
FACADE_FS_8K = """
#version 330 core
in vec3 v_wp;
in vec3 v_n;
in vec2 v_uv;
in vec3 v_tint;
in float v_is_tex;
out vec4 fragColor;

uniform sampler2D u_tex_facade;
uniform vec3 u_ego_pos;
uniform vec3 u_eye_pos;
uniform vec3 u_fog_col;
uniform float u_fog_start;
uniform float u_fog_end;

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
    vec3 N = normalize(v_n);
    vec3 L = normalize(vec3(-0.48, 0.76, 0.43));
    float ndl = max(dot(N, L), 0.0);
    float base_ao = smoothstep(0.0, 1.35, v_wp.y) * 0.15 + 0.85;

    vec3 col;
    if (v_is_tex > 0.5) {
        // Pure 8K Single-Best-View super-resolved real building facade (zero `sky_bleed` hole-punching!)
        vec4 s = texture(u_tex_facade, v_uv);
        float top_ao = 1.0 - 0.10 * smoothstep(0.035, 0.0, v_uv.y);
        col = s.rgb * (0.94 + 0.09 * ndl) * base_ao * top_ao;
    } else {
        float shade = 0.70 + 0.28 * ndl;
        if (N.y > 0.7) {
            // Weathered Beijing tar-felt / gravel concrete apartment rooftop slab
            float n1 = vnoise(v_wp.xz * 1.3);
            float n2 = vnoise(v_wp.xz * 6.0);
            float seam_x = smoothstep(0.95, 1.0, abs(fract(v_wp.x * 0.30) * 2.0 - 1.0));
            float seam_z = smoothstep(0.95, 1.0, abs(fract(v_wp.z * 0.18) * 2.0 - 1.0));
            float rim_ao = smoothstep(0.0, 0.07, min(v_uv.x, 1.0 - v_uv.x)) * smoothstep(0.0, 0.07, min(v_uv.y, 1.0 - v_uv.y));
            vec3 roof_base = mix(v_tint * 0.62, vec3(0.37, 0.38, 0.40), 0.72);
            roof_base *= (0.88 + 0.17 * n1 + 0.08 * n2) * (1.0 - 0.08 * max(seam_x, seam_z));
            col = roof_base * shade * (0.83 + 0.17 * rim_ao);
        } else {
            float brick_n = vnoise(vec2(v_wp.x + v_wp.z, v_wp.y * 2.4) * 4.0);
            col = (v_tint * (0.78 + 0.10 * brick_n)) * shade * base_ao;
        }
    }

    float dist = length(v_wp.xz - u_ego_pos.xz);
    float fog = smoothstep(u_fog_start, u_fog_end, dist);
    col = mix(col, u_fog_col, fog);

    float cam_d = length(u_eye_pos - v_wp);
    float alpha = smoothstep(2.2, 5.8, cam_d);
    fragColor = vec4(clamp(col, 0.0, 1.0), alpha);
}
"""

# =============================================================================
# 4. STREET-HORIZON IBL CLEARCOAT + MASKED REAL-CAMERA VEHICLE SHADER
# =============================================================================
VEH_REAL_VS = """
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

VEH_REAL_FS = """
#version 330 core
in vec3 v_wp;
in vec3 v_wnrm;
in vec3 v_lpos;
in vec3 v_lnrm;
out vec4 fragColor;

uniform sampler2D u_veh_atlas;
uniform int u_slot;
uniform vec3 u_face_flags;    // (has_rear, has_front, has_side): 1.0 ONLY for verified masked camera photos!
uniform vec3 u_veh_dims;      // (bw, bh, bl)
uniform float u_part_mode;    // 0 = body, 1 = smoked glass, 2 = PBR trim/wheels/lights

uniform vec3 u_base_color;
uniform float u_metallic;
uniform float u_roughness;
uniform float u_clearcoat;
uniform vec3 u_emissive;

uniform vec3 u_eye_pos;
uniform vec3 u_ego_pos;
uniform vec3 u_fog_col;
uniform float u_fog_start;
uniform float u_fog_end;

vec3 sampleStreetIBL(vec3 R) {
    // Realistic Beijing street environment dome:
    //   R.y < 0.02  -> dark asphalt pavement bounce
    //   R.y in 0.02..0.24 -> warm brick apartment facades on left/right
    //   R.y > 0.24  -> bright winter overcast sky strip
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
    vec3 V = normalize(u_eye_pos - v_wp);
    vec3 L = normalize(vec3(-0.46, 0.82, 0.34));
    vec3 H = normalize(V + L);

    float ndl = max(dot(N, L), 0.0);
    float ndv = max(dot(N, V), 0.0);
    float ndh = max(dot(N, H), 0.0);
    float fresnel = pow(1.0 - ndv, 4.2);

    vec3 R = reflect(-V, N);
    vec3 env_col = sampleStreetIBL(R);

    // Physical under-body / lower-rocker ground ambient occlusion
    float ground_ao = smoothstep(0.05, 0.52, v_wp.y) * 0.30 + 0.70;
    float hemi = 0.52 + 0.48 * clamp(N.y * 0.5 + 0.5, 0.0, 1.0);

    // Pure multi-coat automotive metallic PBR paint color (bright realistic Beijing overcast daylight!)
    float spec_paint = pow(ndh, mix(18.0, 96.0, 1.0 - u_roughness)) * (0.22 + 0.42 * u_metallic);
    float spec_cc = pow(ndh, 112.0) * 0.48 * u_clearcoat;
    vec3 pbr_paint = u_base_color * (0.72 * hemi + 0.46 * ndl) * ground_ao;
    pbr_paint = mix(pbr_paint, env_col * (0.55 + 0.45 * u_base_color), clamp((0.06 + 0.30 * fresnel) * u_clearcoat + 0.10 * u_metallic, 0.0, 0.46));
    pbr_paint += vec3(spec_paint + spec_cc);

    vec3 col;
    if (u_part_mode > 2.5) {
        // Natural Beijing winter scholar tree bark & sky-lit upper twigs (optical atmospheric blend!)
        float twig_sky = smoothstep(3.5, 11.2, v_wp.y) * 0.28;
        vec3 bark_lit = u_base_color * (0.58 * hemi + 0.44 * ndl);
        col = mix(bark_lit, u_fog_col * 0.88, twig_sky);
    } else if (u_part_mode > 0.5 && u_part_mode < 1.5) {
        // Curved smoked automotive cabin glass reflecting Beijing winter sky & brick skyline!
        float refl_w = clamp(0.18 + 0.62 * fresnel, 0.0, 0.78);
        col = mix(u_base_color * 0.85, env_col, refl_w) + vec3(pow(ndh, 128.0) * 0.62);
    } else if (u_part_mode < 0.5 && u_slot >= 0) {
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
        vec3 tex_r = raw_r * clamp(mix(1.0, tgt_lum / max(dot(raw_r, vec3(0.299, 0.587, 0.114)), 0.08), 0.55), 0.72, 1.85);
        float has_r = u_face_flags.x * step(v_lnrm.z, -0.15) * fy_mask * fx_r;

        float uf = clamp(0.5 - (v_lpos.x / (bw * 0.94)), 0.025, 0.975);
        float fx_f = smoothstep(0.04, 0.16, min(uf, 1.0 - uf));
        vec3 raw_f = texture(u_veh_atlas, vec2(su0 + 0.0625 + uf * 0.0625, sv0 + vp_y * 0.0625)).rgb;
        vec3 tex_f = raw_f * clamp(mix(1.0, tgt_lum / max(dot(raw_f, vec3(0.299, 0.587, 0.114)), 0.08), 0.55), 0.72, 1.85);
        float has_f = u_face_flags.y * step(0.15, v_lnrm.z) * fy_mask * fx_f;

        float us = clamp((v_lpos.z / (bl * 0.94)) + 0.5, 0.020, 0.980);
        float fz_s = smoothstep(0.04, 0.14, min(us, 1.0 - us));
        vec3 raw_s = texture(u_veh_atlas, vec2(su0 + us * 0.125, sv0 + 0.0625 + vp_y * 0.0625)).rgb;
        vec3 tex_s = raw_s * clamp(mix(1.0, tgt_lum / max(dot(raw_s, vec3(0.299, 0.587, 0.114)), 0.08), 0.55), 0.72, 1.85);
        float has_s = u_face_flags.z * fy_mask * fz_s;

        vec3 an = abs(v_lnrm);
        float wx = pow(an.x, 3.2);
        float wy = pow(max(v_lnrm.y, 0.0), 3.0);
        float wz = pow(an.z, 3.2);
        float wsum = max(wx + wy + wz, 1e-4);

        vec3 photo_x = mix(pbr_paint, tex_s * (0.88 + 0.22 * ndl) * ground_ao + env_col * (0.14 * fresnel) + vec3(spec_cc * 0.70), has_s * 0.78);
        float has_fb = (v_lnrm.z < 0.0) ? has_r : has_f;
        vec3 tex_fb = (v_lnrm.z < 0.0) ? tex_r : tex_f;
        vec3 photo_z = mix(pbr_paint, tex_fb * (0.90 + 0.20 * ndl) * ground_ao + env_col * (0.14 * fresnel) + vec3(spec_cc * 0.70), has_fb * 0.80);

        col = (wx * photo_x + wz * photo_z + wy * pbr_paint) / wsum;
    } else {
        // PBR automotive parts (ego Deep Blue Model Y, unobserved cars, alloy rims, tires, LED lights)
        float spec_p = pow(ndh, mix(14.0, 96.0, 1.0 - u_roughness)) * (0.20 + 0.50 * u_metallic + 0.38 * u_clearcoat);
        vec3 base_lit = u_base_color * (0.68 * hemi + 0.48 * ndl) * ground_ao;
        float ibl_amt = clamp((0.06 + 0.34 * fresnel) * u_clearcoat + 0.12 * u_metallic, 0.0, 0.54);
        col = mix(base_lit, env_col * (0.56 + 0.44 * u_base_color), ibl_amt) + vec3(spec_p) + u_emissive;
    }

    float dist = length(v_wp.xz - u_ego_pos.xz);
    float fog = smoothstep(u_fog_start, u_fog_end, dist);
    col = mix(col, u_fog_col, fog);
    fragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
}
"""


def _build_detailed_beijing_facade_mesh(spine: dict, fac_cfg: dict, side_sign: float, extrude_depth: float = 15.5) -> np.ndarray:
    """
    Build 8K-textured Beijing 5-story brick apartment & commercial blocks across the full avenue:
      - Calibrated street-wall depth with recessed weathered tar/concrete rooftop slab & parapet coping
      - Intersection / sharp-turn automatic plaza opening: splits facade blocks cleanly before & after
        high-curvature turn zones (`|Δpsi|` >= 12 deg over 18m or inner-turn radius < 2.2 * lat) so walls
        never self-intersect, fold inside-out, or seal off city intersections!
      - Gentle-curve inner-side depth clamping so back walls never fold across tight bends.
    """
    sx = np.array(spine["x"], dtype=np.float64)
    sz = np.array(spine["z"], dtype=np.float64)
    sp = np.unwrap(np.array(spine["psi"], dtype=np.float64))
    h_max = float(fac_cfg["h_tex_max"])
    n = len(sx)
    if n < 2:
        return np.zeros((0, 12), dtype=np.float32)

    # Arc-length & smoothed signed curvature `kappa[i] = dpsi / ds` for intersection opening & anti-fold
    ds_seg = np.maximum(np.hypot(np.diff(sx), np.diff(sz)), 1e-4)
    s_arc = np.concatenate([[0.0], np.cumsum(ds_seg)])
    win = min(8, max(2, n // 12))
    kappa = np.zeros(n, dtype=np.float64)
    turn_deg_18m = np.zeros(n, dtype=np.float64)
    for i in range(n):
        ia = max(0, i - win)
        ib = min(n - 1, i + win)
        arc_span = max(s_arc[ib] - s_arc[ia], 1e-3)
        dpsi_w = sp[ib] - sp[ia]
        kappa[i] = dpsi_w / arc_span
        turn_deg_18m[i] = abs(dpsi_w) * (180.0 / math.pi) * (18.0 / max(arc_span, 6.0))

    blocks = fac_cfg.get("blocks", [])
    if not blocks:
        lats = np.array(fac_cfg.get("lats", [15.3]), dtype=np.float64)
        heights = np.array(fac_cfg.get("heights", [15.6]), dtype=np.float64)
        blocks = [{"i0": 0, "i1": n - 1, "lat": float(np.median(lats)), "height": float(np.median(heights)), "depth": extrude_depth, "side_rgb": [0.56, 0.48, 0.45]}]

    verts = []

    def _quad(p0, p1, p2, p3, nrm, uv0, uv1, uv2, uv3, tint, is_tex: float):
        nx, ny, nz = nrm
        tr, tg, tb = tint
        for p, uv in ((p0, uv0), (p1, uv1), (p2, uv2), (p0, uv0), (p2, uv2), (p3, uv3)):
            verts.append((p[0], p[1], p[2], nx, ny, nz, uv[0], uv[1], tr, tg, tb, is_tex))

    for b_idx, blk in enumerate(blocks):
        i0_raw = max(0, int(blk["i0"]))
        next_i0 = int(blocks[b_idx + 1]["i0"]) if (b_idx + 1 < len(blocks)) else int(blk["i1"])
        i1_raw = min(n - 1, max(int(blk["i1"]), next_i0))
        if i1_raw <= i0_raw:
            continue

        lat_in = float(blk["lat"])
        h_blk = float(blk["height"])
        d_blk = float(blk.get("depth", extrude_depth))
        side_tint = tuple(float(v) for v in blk.get("side_rgb", [0.56, 0.48, 0.45]))
        par_tint = tuple(float(v * 0.88) for v in side_tint)
        vt = max(0.0, 1.0 - h_blk / h_max)

        # Open high-curvature intersection / sharp-turn zones cleanly (with +-5m crosswalk plaza margin)
        is_open = (turn_deg_18m >= 12.0) | ((side_sign * kappa * lat_in) >= 0.34)
        if np.any(is_open):
            open_idx = np.nonzero(is_open)[0]
            open_s = s_arc[open_idx]
            is_open_pad = is_open.copy()
            for idx_k in range(i0_raw, i1_raw + 1):
                if not is_open_pad[idx_k] and np.min(np.abs(open_s - s_arc[idx_k])) <= 5.0:
                    is_open_pad[idx_k] = True
            # Extract contiguous non-open sub-runs of at least 6m length
            sub_runs = []
            cur_s = None
            for idx_k in range(i0_raw, i1_raw + 1):
                if not is_open_pad[idx_k]:
                    if cur_s is None:
                        cur_s = idx_k
                else:
                    if cur_s is not None:
                        if idx_k - 1 > cur_s and (s_arc[idx_k - 1] - s_arc[cur_s]) >= 6.0:
                            sub_runs.append((cur_s, idx_k - 1))
                        cur_s = None
            if cur_s is not None and i1_raw > cur_s and (s_arc[i1_raw] - s_arc[cur_s]) >= 6.0:
                sub_runs.append((cur_s, i1_raw))
        else:
            sub_runs = [(i0_raw, i1_raw)]

        def _eff_depth(idx: int) -> float:
            k_in = side_sign * kappa[idx]
            if k_in > 0.002:
                max_r = (0.72 / k_in) - lat_in
                return float(np.clip(min(d_blk, max_r), 3.0, d_blk))
            return d_blk

        def _pt(idx: int, lat_off: float, y: float):
            c_i, s_i = math.cos(sp[idx]), math.sin(sp[idx])
            l_s = side_sign * lat_off
            return (float(sx[idx] + l_s * c_i), float(y), float(sz[idx] - l_s * s_i))

        hp = h_blk + 0.34
        wp_t = 0.36

        for i0, i1 in sub_runs:
            for i in range(i0, i1):
                u0 = i / float(n - 1)
                u1 = (i + 1) / float(n - 1)
                c0, s0 = math.cos(sp[i]), math.sin(sp[i])
                nx_in, nz_in = -side_sign * c0, side_sign * s0
                d0 = _eff_depth(i)
                d1 = _eff_depth(i + 1)

                fb0 = _pt(i, lat_in, 0.0);           ft0 = _pt(i, lat_in, h_blk)
                fb1 = _pt(i + 1, lat_in, 0.0);       ft1 = _pt(i + 1, lat_in, h_blk)
                bb0 = _pt(i, lat_in + d0, 0.0);      bt0 = _pt(i, lat_in + d0, h_blk)
                bb1 = _pt(i + 1, lat_in + d1, 0.0);  bt1 = _pt(i + 1, lat_in + d1, h_blk)

                _quad(fb0, fb1, ft1, ft0, (nx_in, 0.0, nz_in), (u0, 1.0), (u1, 1.0), (u1, vt), (u0, vt), side_tint, 1.0)
                _quad(bb0, bt0, bt1, bb1, (-nx_in, 0.0, -nz_in), (0, 1), (0, 0), (1, 0), (1, 1), side_tint, 0.0)

                ru0 = (i - i0) / float(max(1, i1 - i0))
                ru1 = (i + 1 - i0) / float(max(1, i1 - i0))
                _quad(ft0, ft1, bt1, bt0, (0.0, 1.0, 0.0), (ru0, 0.0), (ru1, 0.0), (ru1, 1.0), (ru0, 1.0), side_tint, 0.0)

                pf0 = _pt(i, lat_in, hp);            pf1 = _pt(i + 1, lat_in, hp)
                po0 = _pt(i, lat_in + wp_t, hp);     po1 = _pt(i + 1, lat_in + wp_t, hp)
                pb0 = _pt(i, lat_in + wp_t, h_blk);  pb1 = _pt(i + 1, lat_in + wp_t, h_blk)
                _quad(ft0, ft1, pf1, pf0, (nx_in, 0.0, nz_in), (0, 1), (1, 1), (1, 0), (0, 0), par_tint, 0.0)
                _quad(pf0, pf1, po1, po0, (0.0, 1.0, 0.0), (0, 0), (1, 0), (1, 1), (0, 1), par_tint, 0.0)
                _quad(pb0, po0, po1, pb1, (-nx_in, 0.0, -nz_in), (0, 1), (0, 0), (1, 0), (1, 1), par_tint, 0.0)

            d_start = _eff_depth(i0)
            d_end = _eff_depth(i1)
            c_s, s_s = math.cos(sp[i0]), math.sin(sp[i0])
            _quad(_pt(i0, lat_in, 0.0), _pt(i0, lat_in + d_start, 0.0), _pt(i0, lat_in + d_start, h_blk), _pt(i0, lat_in, h_blk), (-s_s, 0.0, -c_s), (0, 1), (1, 1), (1, 0), (0, 0), side_tint, 0.0)
            c_e, s_e = math.cos(sp[i1]), math.sin(sp[i1])
            _quad(_pt(i1, lat_in, 0.0), _pt(i1, lat_in, h_blk), _pt(i1, lat_in + d_end, h_blk), _pt(i1, lat_in + d_end, 0.0), (s_e, 0.0, c_e), (0, 1), (0, 0), (1, 0), (1, 1), side_tint, 0.0)

            if h_blk >= 12.0 and (i1 - i0) >= 14 and min(d_start, d_end) >= 8.0:
                for frac_p in (0.33, 0.72):
                    im0 = i0 + int((i1 - i0) * frac_p) - 2
                    im1 = min(i1, im0 + 4)
                    if im1 <= im0:
                        continue
                    pl0, pl1 = lat_in + 3.4, lat_in + 7.2
                    ph_top = h_blk + 2.20
                    cm, sm = math.cos(sp[im0]), math.sin(sp[im0])
                    nx_m, nz_m = -side_sign * cm, side_sign * sm
                    q00 = _pt(im0, pl0, h_blk); q10 = _pt(im1, pl0, h_blk)
                    q01 = _pt(im0, pl0, ph_top); q11 = _pt(im1, pl0, ph_top)
                    b00 = _pt(im0, pl1, h_blk); b10 = _pt(im1, pl1, h_blk)
                    b01 = _pt(im0, pl1, ph_top); b11 = _pt(im1, pl1, ph_top)
                    _quad(q00, q10, q11, q01, (nx_m, 0.0, nz_m), (0, 1), (1, 1), (1, 0), (0, 0), par_tint, 0.0)
                    _quad(q01, q11, b11, b01, (0.0, 1.0, 0.0), (0, 0), (1, 0), (1, 1), (0, 1), par_tint, 0.0)
                    _quad(b00, b01, b11, b10, (-nx_m, 0.0, -nz_m), (0, 1), (0, 0), (1, 0), (1, 1), par_tint, 0.0)
                    _quad(q00, q01, b01, b00, (-sm, 0.0, -cm), (0, 1), (0, 0), (1, 0), (1, 1), par_tint, 0.0)
                    _quad(q10, b10, b11, q11, (sm, 0.0, cm), (0, 1), (1, 1), (1, 0), (0, 0), par_tint, 0.0)

    return np.array(verts, dtype=np.float32) if verts else np.zeros((0, 12), dtype=np.float32)


def _build_real_overpass_mesh(spine: dict, z_bridge: float = 151.5) -> np.ndarray:
    """
    Build an architecturally accurate, crisp 3D Beijing Municipal Steel-Box Pedestrian Overpass
    at `z = 151.5m` (spanning right past the `z = 144m` crosswalk, matching `FRONT CAM` 1:1):
      - Painted light warm-gray steel box girder (`y = 4.78 .. 5.62m`) with vertical stiffener ribs
        and recessed dark steel soffit
      - Centered municipal blue directional road signboard + yellow clearance badge
      - See-through 3D pedestrian balustrade railing (`y = 5.62 .. 6.72m`: slender vertical posts +
        stainless top & mid rails so winter sky & trees remain naturally visible through the railing!)
      - Sidewalk cylindrical/octagonal piers (`lat = +-11.4m`) + open-stringer stepped stair beams
        (open underneath so sidewalks & storefronts remain completely unobstructed!)
    """
    sx = np.array(spine["x"], dtype=np.float64)
    sz = np.array(spine["z"], dtype=np.float64)
    sp = np.array(spine["psi"], dtype=np.float64)
    order = np.argsort(sz)
    bx0 = float(np.interp(z_bridge, sz[order], sx[order]))
    bpsi = float(np.interp(z_bridge, sz[order], sp[order]))
    cb, sb = math.cos(bpsi), math.sin(bpsi)

    def _bpt(lat: float, y: float, dz: float):
        return (float(bx0 + lat * cb + dz * sb), float(y), float(z_bridge - lat * sb + dz * cb))

    verts = []
    steel_light = (0.76, 0.78, 0.80)
    steel_rib = (0.64, 0.66, 0.69)
    soffit_dark = (0.40, 0.42, 0.45)
    pier_conc = (0.60, 0.62, 0.64)
    rail_metal = (0.70, 0.73, 0.77)
    sign_blue = (0.11, 0.34, 0.72)
    sign_white = (0.93, 0.95, 0.97)
    warn_yellow = (0.92, 0.74, 0.10)

    def _q(p0, p1, p2, p3, nrm, tint):
        for p in (p0, p1, p2, p0, p2, p3):
            verts.append((p[0], p[1], p[2], nrm[0], nrm[1], nrm[2], 0.5, 0.5, tint[0], tint[1], tint[2], 0.0))

    def _box(lat0, lat1, y0, y1, dz0, dz1, tint):
        la, lb = max(lat0, lat1), min(lat0, lat1)
        za, zb = min(dz0, dz1), max(dz0, dz1)
        # South (-Z), North (+Z), Top (+Y), Bottom (-Y), Left (+lat), Right (-lat)
        _q(_bpt(la, y0, za), _bpt(lb, y0, za), _bpt(lb, y1, za), _bpt(la, y1, za), (-sb, 0.0, -cb), tint)
        _q(_bpt(lb, y0, zb), _bpt(la, y0, zb), _bpt(la, y1, zb), _bpt(lb, y1, zb), (sb, 0.0, cb), tint)
        _q(_bpt(la, y1, za), _bpt(lb, y1, za), _bpt(lb, y1, zb), _bpt(la, y1, zb), (0.0, 1.0, 0.0), tint)
        _q(_bpt(lb, y0, za), _bpt(la, y0, za), _bpt(la, y0, zb), _bpt(lb, y0, zb), (0.0, -1.0, 0.0), soffit_dark)
        _q(_bpt(la, y0, zb), _bpt(la, y0, za), _bpt(la, y1, za), _bpt(la, y1, zb), (cb, 0.0, -sb), tint)
        _q(_bpt(lb, y0, za), _bpt(lb, y0, zb), _bpt(lb, y1, zb), _bpt(lb, y1, za), (-cb, 0.0, sb), tint)

    lat_l, lat_r = 14.6, -14.8
    dz_f, dz_b = -1.55, 1.55
    y_bot, y_top_g = 4.78, 5.64

    # 1. Main Steel Box Girder + Top Cantilever Flange + Vertical Stiffener Ribs
    _box(lat_l, lat_r, y_bot, y_top_g, dz_f, dz_b, steel_light)
    _box(lat_l + 0.15, lat_r - 0.15, y_top_g, y_top_g + 0.10, dz_f - 0.08, dz_b + 0.08, steel_rib)
    for rl in np.arange(-13.2, 13.8, 2.4):
        _box(rl + 0.05, rl - 0.05, y_bot + 0.04, y_top_g - 0.02, dz_f - 0.04, dz_f, steel_rib)

    # 2. Municipal Blue Traffic Signboard (`交大东路` style) + Yellow `4.5m` Clearance Warning Sign on South Face
    _box(2.60, -1.80, 4.90, 5.56, dz_f - 0.09, dz_f - 0.03, sign_white)
    _box(2.52, -1.72, 4.95, 5.51, dz_f - 0.11, dz_f - 0.08, sign_blue)
    _box(-2.50, -3.18, 4.92, 5.54, dz_f - 0.10, dz_f - 0.04, warn_yellow)

    # 3. See-Through 3D Upper Pedestrian Balustrade Railing (South & North edges, `y = 5.74 .. 6.72m`)
    for dz_r in (dz_f + 0.06, dz_b - 0.06):
        # Continuous stainless top handrail & mid crossbar
        _box(lat_l, lat_r, 6.64, 6.72, dz_r - 0.04, dz_r + 0.04, rail_metal)
        _box(lat_l, lat_r, 6.16, 6.21, dz_r - 0.03, dz_r + 0.03, rail_metal)
        # Slender vertical railing stanchions every 1.35m (sky & trees visible right through!)
        for pl in np.arange(lat_r + 0.3, lat_l - 0.1, 1.35):
            _box(pl + 0.035, pl - 0.035, 5.74, 6.64, dz_r - 0.035, dz_r + 0.035, steel_rib)

    # 4. Left & Right Sidewalk Concrete Piers (`lat = +-11.4m`) + Connected Sloped Stair Stringer Beams & Handrails
    for sgn, lp in ((+1.0, 11.35), (-1.0, -11.55)):
        _box(lp + 0.46, lp - 0.46, 0.0, y_bot, -0.68, 0.68, pier_conc)
        # Landing platform connecting main girder out to outer sidewalk stair flight (`lat = +-11.4 .. +-14.0m`)
        _box(sgn * 11.0, sgn * 14.05, y_bot + 0.15, y_top_g, dz_f, dz_b * 0.4, steel_light)

        # Continuous slim inclined stair stringer beam (`0.38m` thick, completely open underneath!) + sloped top handrail
        lr_in = min(sgn * 12.65, sgn * 13.95)
        lr_out = max(sgn * 12.65, sgn * 13.95)
        z_top_s, z_bot_s = dz_f, dz_f - 10.8
        y_hi0, y_lo0 = y_top_g, y_top_g - 0.42
        y_hi1, y_lo1 = 0.45, 0.03
        # Top stepped tread slope, bottom soffit slope, outer & inner stringer cheeks, plus slender handrail
        _q(_bpt(lr_out, y_hi1, z_bot_s), _bpt(lr_in, y_hi1, z_bot_s), _bpt(lr_in, y_hi0, z_top_s), _bpt(lr_out, y_hi0, z_top_s), (0.0, 0.90, -0.43), steel_light)
        _q(_bpt(lr_in, y_lo1, z_bot_s), _bpt(lr_out, y_lo1, z_bot_s), _bpt(lr_out, y_lo0, z_top_s), _bpt(lr_in, y_lo0, z_top_s), (0.0, -0.90, 0.43), soffit_dark)
        _q(_bpt(lr_out, y_lo1, z_bot_s), _bpt(lr_out, y_hi1, z_bot_s), _bpt(lr_out, y_hi0, z_top_s), _bpt(lr_out, y_lo0, z_top_s), (cb, 0.0, -sb), steel_rib)
        _q(_bpt(lr_in, y_lo0, z_top_s), _bpt(lr_in, y_hi0, z_top_s), _bpt(lr_in, y_hi1, z_bot_s), _bpt(lr_in, y_lo1, z_bot_s), (-cb, 0.0, sb), steel_rib)
        _box(lr_out, lr_in, 0.0, y_hi1, z_bot_s - 0.35, z_bot_s, pier_conc)
        # Sloped stainless stair handrail (`+0.92m` above ramp)
        for lr_h in (lr_in + 0.05, lr_out - 0.05):
            _q(_bpt(lr_h + 0.03, y_hi1 + 0.88, z_bot_s), _bpt(lr_h - 0.03, y_hi1 + 0.88, z_bot_s),
               _bpt(lr_h - 0.03, y_hi0 + 0.92, z_top_s), _bpt(lr_h + 0.03, y_hi0 + 0.92, z_top_s), (0.0, 0.90, -0.43), rail_metal)

    return np.array(verts, dtype=np.float32)


def compute_fsd15_drone_camera(
    ego_frames: List[dict],
    ego_idx: int,
) -> Tuple[Tuple[float, float, float], Tuple[float, float, float], float]:
    n = max(1, len(ego_frames) - 1)
    prog = float(np.clip(ego_idx / float(n), 0.0, 1.0))
    rise = 0.5 - 0.5 * math.cos(prog * math.pi)
    eye_h = 10.2 + 1.0 * rise
    eye_z = -12.5 - 0.4 * rise
    steer_deg = float(ego_frames[ego_idx].get("steer", 0.0))
    lat_look = float(np.clip(-steer_deg * 0.035, -0.8, 0.8))
    eye_local = (0.0, eye_h, eye_z)
    target_local = (lat_look, 0.88, 10.8 + 0.8 * rise)
    fov_y_deg = 47.0
    return eye_local, target_local, fov_y_deg


class FSD15HybridManifoldGL:
    """
    2560x1440 SSAA Photorealistic OpenGL Street Manifold:
      - 8K Single-Best-View Super-Resolved Facades (`15.2m / 15.4m` true avenue width, `253m` length)
      - 2.34 cm/px Extended Corridor Road (`z = -15m .. +225m`)
      - Exact `z = 161.2m` Real-Photo Pedestrian Overpass
      - Masked Real-Camera Vehicle Textures + Street-Horizon IBL Clearcoat + Deep Blue Model Y
    """

    def __init__(
        self,
        scene: dict,
        asset_dir: str,
        hd_meta: Optional[dict] = None,
        width: int = 2560,
        height: int = 1440,
        steer_ratio: float = 14.5,
    ):
        self.width = width
        self.height = height
        self.steer_ratio = steer_ratio
        self.wheel_spin_rad = 0.0
        self.scene = scene
        self.hd_meta = hd_meta

        self.ctx = moderngl.create_standalone_context()
        self.prog_sky = self.ctx.program(vertex_shader=SKY_VS, fragment_shader=SKY_FS)
        self.prog_ortho = self.ctx.program(vertex_shader=ORTHO_DUAL_VS, fragment_shader=ORTHO_DUAL_FS)
        self.prog_facade = self.ctx.program(vertex_shader=FACADE_VS, fragment_shader=FACADE_FS_8K)
        self.prog_veh = self.ctx.program(vertex_shader=VEH_REAL_VS, fragment_shader=VEH_REAL_FS)
        self.prog_shd = self.ctx.program(vertex_shader=SHADOW_VS, fragment_shader=SHADOW_FS)

        self.tex_col = self.ctx.texture((width, height), 4)
        self.tex_dep = self.ctx.depth_texture((width, height))
        self.fbo = self.ctx.framebuffer(color_attachments=[self.tex_col], depth_attachment=self.tex_dep)

        self.fog_col = (0.775, 0.798, 0.828)
        self.base_floor = (0.455, 0.465, 0.482)
        self.fog_start = 108.0
        self.fog_end = 228.0

        q_ndc = np.array([-1, -1, 1, -1, 1, 1, -1, -1, 1, 1, -1, 1], dtype=np.float32)
        self.vao_sky = self.ctx.simple_vertex_array(self.prog_sky, self.ctx.buffer(q_ndc.tobytes()), "in_xy")
        self.vao_shd = self.ctx.simple_vertex_array(self.prog_shd, self.ctx.buffer(q_ndc.tobytes()), "in_quad")

        # 0. Real-Photo Direction-Indexed Sky & Far-Horizon Panorama (`open-reality-view` SkyPanorama)
        self.has_sky_pano = False
        sky_p_path = hd_meta.get("sky_far_pano_png", "") if hd_meta else ""
        if sky_p_path and os.path.exists(sky_p_path):
            sp_bgr = cv2.imread(sky_p_path, cv2.IMREAD_COLOR)
            sp_rgb = cv2.cvtColor(sp_bgr, cv2.COLOR_BGR2RGB)
            sph, spw = sp_rgb.shape[:2]
            self.tex_sky_pano = self.ctx.texture((spw, sph), 3, data=sp_rgb.tobytes())
            self.tex_sky_pano.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
            self.tex_sky_pano.build_mipmaps()
            self.tex_sky_pano.repeat_x = True
            self.tex_sky_pano.repeat_y = False
            self.has_sky_pano = True
        else:
            self.tex_sky_pano = self.ctx.texture((4, 4), 3)

        # 1. Wide Ground Orthophoto + Extended 240m x 48m (2.34 cm/px) Corridor Orthophoto
        ortho_path = os.path.join(asset_dir, scene["meta"]["ortho_png"])
        o_bgra = cv2.imread(ortho_path, cv2.IMREAD_UNCHANGED)
        o_rgb = cv2.cvtColor(o_bgra[:, :, :3], cv2.COLOR_BGR2RGB)
        o_a = o_bgra[:, :, 3]
        oh, ow = o_rgb.shape[:2]
        self.tex_ortho_wide_rgb = self.ctx.texture((ow, oh), 3, data=o_rgb.tobytes())
        self.tex_ortho_wide_rgb.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
        self.tex_ortho_wide_rgb.build_mipmaps()
        self.tex_ortho_wide_rgb.anisotropy = 8.0
        self.tex_ortho_wide_a = self.ctx.texture((ow, oh), 1, data=o_a.tobytes())
        self.tex_ortho_wide_a.filter = (moderngl.LINEAR, moderngl.LINEAR)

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

        # 2. Extended Corridor Spine (`z = -18m .. +235m`) & Single-Best-View 8K Facades (`15.2m / 15.4m`)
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

        # 3. Exact `z = 161.2m` Real-Photo Pedestrian Overpass Bridge
        self.overpass_vao = None
        self.overpass_tex = None
        if hd_meta and os.path.exists(hd_meta.get("overpass_hd_png", "")):
            ov_bgr = cv2.imread(hd_meta["overpass_hd_png"], cv2.IMREAD_COLOR)
            ov_rgba = np.dstack([cv2.cvtColor(ov_bgr, cv2.COLOR_BGR2RGB), np.full(ov_bgr.shape[:2], 255, np.uint8)])
            oh_b, ow_b = ov_rgba.shape[:2]
            self.overpass_tex = self.ctx.texture((ow_b, oh_b), 4, data=ov_rgba.tobytes())
            self.overpass_tex.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
            self.overpass_tex.build_mipmaps()
            self.overpass_tex.anisotropy = 8.0
            omesh = _build_real_overpass_mesh(self.active_spine, float(hd_meta.get("overpass_z", 161.2)))
            self.overpass_vao = self.ctx.vertex_array(
                self.prog_facade,
                [(self.ctx.buffer(omesh.tobytes()), "3f 3f 2f 3f 1f", "in_pos", "in_normal", "in_uv", "in_tint", "in_is_tex")],
            )

        # 4. Z-Occluded SegFormer-Masked Real-Vehicle 4096x4096 Mega-Atlas
        self.vehicle_slots = hd_meta.get("vehicle_slots", {}) if hd_meta else {}
        if hd_meta and os.path.exists(hd_meta.get("vehicles_mega_atlas", "")):
            va_bgr = cv2.imread(hd_meta["vehicles_mega_atlas"], cv2.IMREAD_COLOR)
            va_rgb = cv2.cvtColor(va_bgr, cv2.COLOR_BGR2RGB)
            vh_a, vw_a = va_rgb.shape[:2]
            self.tex_veh_atlas = self.ctx.texture((vw_a, vh_a), 3, data=va_rgb.tobytes())
            self.tex_veh_atlas.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
            self.tex_veh_atlas.build_mipmaps()
            self.tex_veh_atlas.anisotropy = 8.0
        else:
            self.tex_veh_atlas = self.ctx.texture((8, 8), 3)

        # 5. High-Poly Traffic Vehicles, 11.5m Winter Trees, Sidewalk Shared Bikes & Hero Deep Blue Model Y
        raw_assets = build_highpoly_traffic_assets()
        self.veh_vaos = {}
        for cn in ("sedan", "suv", "truck", "bus", "rider", "pedestrian", "winter_tree", "shared_bike"):
            self.veh_vaos[cn] = {
                pk: self._make_vao(self.prog_veh, v, n, f)
                for pk, (v, n, f) in raw_assets[cn].items()
                if len(v) > 0
            }

        self.avenue_trees = self._generate_calibrated_avenue_trees(self.active_spine)
        self.sidewalk_bikes = self._generate_sidewalk_bike_placements(self.active_spine)

        # Bind Hero Deep Blue Model Y to `prog_veh` so it ALSO receives full Street-Horizon IBL Clearcoat & Smoked Glass!
        self.tesla = build_tesla_model()
        self.ego_vaos = {k: self._make_vao(self.prog_veh, v, n, f) for k, (v, n, f) in self.tesla["static_parts"].items() if len(v) > 0}
        self.wheel_vaos = {
            side: {pk: self._make_vao(self.prog_veh, v, n, f) for pk, (v, n, f) in parts.items() if len(v) > 0}
            for side, parts in self.tesla["wheel_meshes"].items()
        }

    def _generate_calibrated_avenue_trees(self, spine: dict) -> List[Tuple[float, float]]:
        """
        Place Beijing 交大东路 winter scholar trees along the left (`+10.2m`) and right (`-10.4m`)
        curb tree-pits across the full `235m` avenue, leaving a natural clearing at the `z = 146..172m`
        crosswalk & pedestrian overpass intersection!
        """
        sx = np.array(spine["x"], dtype=np.float64)
        sz = np.array(spine["z"], dtype=np.float64)
        sp = np.array(spine["psi"], dtype=np.float64)
        order = np.argsort(sz)
        rng = np.random.default_rng(202612)
        trees = []
        for side_s, base_lat, z_off in ((+1.0, 10.25, 2.0), (-1.0, 10.45, 6.2)):
            z_cur = -8.0 + z_off
            while z_cur < 224.0:
                if not (144.5 <= z_cur <= 173.5):
                    tx0 = float(np.interp(z_cur, sz[order], sx[order]))
                    tp0 = float(np.interp(z_cur, sz[order], sp[order]))
                    lat = side_s * (base_lat + float(rng.uniform(-0.18, 0.18)))
                    trees.append((tx0 + lat * math.cos(tp0), z_cur - lat * math.sin(tp0)))
                z_cur += float(rng.uniform(8.8, 10.8))
        return trees

    def _generate_sidewalk_bike_placements(self, spine: dict) -> List[Tuple[float, float, float, Tuple[float, float, float]]]:
        """Place clusters of parked Meituan Yellow & Hellobike Blue shared bikes on the 5m Beijing sidewalks (`lat = +-12.1m`)."""
        sx = np.array(spine["x"], dtype=np.float64)
        sz = np.array(spine["z"], dtype=np.float64)
        sp = np.array(spine["psi"], dtype=np.float64)
        order = np.argsort(sz)
        rng = np.random.default_rng(1213)
        bikes = []
        for z_cl, side_s, count in (
            (22.5, -1.0, 5), (39.0, -1.0, 6), (57.0, -1.0, 5), (75.5, -1.0, 6), (98.0, -1.0, 5), (122.0, -1.0, 5), (182.0, -1.0, 5),
            (31.0, +1.0, 4), (64.0, +1.0, 5), (90.0, +1.0, 4), (118.0, +1.0, 5), (186.0, +1.0, 4),
        ):
            for k in range(count):
                zb = z_cl + k * 0.70 + float(rng.uniform(-0.10, 0.10))
                bx0 = float(np.interp(zb, sz[order], sx[order]))
                bp0 = float(np.interp(zb, sz[order], sp[order]))
                lat = side_s * (12.05 + float(rng.uniform(-0.22, 0.25)))
                xw = bx0 + lat * math.cos(bp0)
                zw = zb - lat * math.sin(bp0)
                yaw = bp0 + side_s * 1.22 + float(rng.uniform(-0.14, 0.14))
                col = (0.94, 0.72, 0.06) if (rng.random() < 0.72) else (0.10, 0.56, 0.90)
                bikes.append((xw, zw, yaw, col))
        return bikes

    def _make_vao(self, prog, v, n, f):
        inter = np.hstack([v, n]).astype(np.float32)
        vbo = self.ctx.buffer(inter.tobytes())
        ibo = self.ctx.buffer(f.astype(np.uint32).tobytes())
        return self.ctx.vertex_array(prog, [(vbo, "3f 3f", "in_pos", "in_normal")], index_buffer=ibo)

    def _set_veh_mat(self, part_mode: float, base_col, metallic=0.2, roughness=0.3, clearcoat=0.5, emissive=(0.0, 0.0, 0.0)):
        self.prog_veh["u_part_mode"].value = float(part_mode)
        self.prog_veh["u_base_color"].value = base_col
        self.prog_veh["u_metallic"].value = float(metallic)
        self.prog_veh["u_roughness"].value = float(roughness)
        self.prog_veh["u_clearcoat"].value = float(clearcoat)
        self.prog_veh["u_emissive"].value = emissive

    def _draw_shadow(self, vp_bytes, xw, zw, yaw, rx, rz, strength=0.64):
        m = mat4_pos_yaw_scale(xw, 0.012, zw, yaw, rx, 1.0, rz)
        self.prog_shd["u_vp"].write(vp_bytes)
        self.prog_shd["u_model"].write(m.T.astype(np.float32).tobytes())
        self.prog_shd["u_color"].value = (0.035, 0.040, 0.052)
        self.prog_shd["u_strength"].value = float(strength)
        self.prog_shd["u_ring_mode"].value = 0.0
        self.vao_shd.render(moderngl.TRIANGLES)

    def _read_linear_depth(self, near: float, far: float) -> np.ndarray:
        dep_buf = np.frombuffer(self.tex_dep.read(), dtype=np.float32).reshape((self.height, self.width))
        dep_buf = np.flipud(dep_buf)
        ndc_z = dep_buf * 2.0 - 1.0
        z_cam = (2.0 * near * far) / np.maximum(far + near - ndc_z * (far - near), 1e-5)
        return np.where(dep_buf < 0.9999, z_cam, far).astype(np.float32)

    def render_base_and_real_actors(
        self,
        ef: dict,
        active_objs: List[dict],
        eye_w: Tuple[float, float, float],
        tgt_w: Tuple[float, float, float],
        fov_y_deg: float,
        near: float = 0.45,
        far: float = 260.0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        ex, ez = float(ef["ex"]), float(ef["ez"])
        aspect = self.width / float(self.height)
        proj = mat4_perspective(fov_y_deg, aspect, near, far)
        view = mat4_look_at(eye_w, tgt_w)
        vp = proj @ view
        vp_bytes = vp.T.astype(np.float32).tobytes()

        self.fbo.use()
        self.ctx.viewport = (0, 0, self.width, self.height)
        self.ctx.enable(moderngl.DEPTH_TEST)
        self.ctx.enable(moderngl.BLEND)
        self.ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
        self.ctx.clear(self.fog_col[0], self.fog_col[1], self.fog_col[2], 1.0, depth=1.0)

        # 0. Photorealistic Beijing Afternoon Winter Sky + Real Far-Avenue Horizon Panorama (`open-reality-view`)
        cam_d = build_drone_camera_dict(eye_w, tgt_w, fov_y_deg, self.width, self.height)
        self.ctx.depth_mask = False
        self.tex_sky_pano.use(location=5)
        self.prog_sky["u_sky_pano"].value = 5
        self.prog_sky["u_has_sky_pano"].value = 1.0 if self.has_sky_pano else 0.0
        self.prog_sky["u_r_w"].value = tuple(float(v) for v in cam_d["r_w"])
        self.prog_sky["u_d_w"].value = tuple(float(v) for v in cam_d["d_w"])
        self.prog_sky["u_f_w"].value = tuple(float(v) for v in cam_d["f_w"])
        tan_hy = math.tan(math.radians(fov_y_deg) * 0.5)
        self.prog_sky["u_tan_half_y"].value = float(tan_hy)
        self.prog_sky["u_tan_half_x"].value = float(tan_hy * aspect)
        self.prog_sky["u_fog_col"].value = self.fog_col
        self.vao_sky.render(moderngl.TRIANGLES)
        self.ctx.depth_mask = True

        # 1. Extended 2.34 cm/px Ultra-HD Ground Orthophoto
        self.tex_ortho_wide_rgb.use(location=0)
        self.tex_ortho_wide_a.use(location=1)
        self.tex_ortho_hd.use(location=2)
        self.prog_ortho["u_vp"].write(vp_bytes)
        self.prog_ortho["u_ortho_wide_rgb"].value = 0
        self.prog_ortho["u_ortho_wide_a"].value = 1
        self.prog_ortho["u_ortho_hd_rgba"].value = 2
        self.prog_ortho["u_has_hd"].value = 1.0 if self.has_hd_ortho else 0.0
        self.prog_ortho["u_hd_bounds"].value = self.hd_ortho_bounds
        self.prog_ortho["u_ego_pos"].value = (ex, 0.0, ez)
        self.prog_ortho["u_base_floor"].value = self.base_floor
        self.prog_ortho["u_fog_col"].value = self.fog_col
        self.prog_ortho["u_fog_start"].value = self.fog_start
        self.prog_ortho["u_fog_end"].value = self.fog_end
        self.vao_ortho.render(moderngl.TRIANGLES)

        # 2. Single-Best-View 8K Beijing 5-Story Brick Facades + Exact z=161.2m Pedestrian Overpass
        self.prog_facade["u_vp"].write(vp_bytes)
        self.prog_facade["u_ego_pos"].value = (ex, 0.0, ez)
        self.prog_facade["u_eye_pos"].value = tuple(float(v) for v in eye_w)
        self.prog_facade["u_fog_col"].value = self.fog_col
        self.prog_facade["u_fog_start"].value = self.fog_start
        self.prog_facade["u_fog_end"].value = self.fog_end
        for side_k in ("left", "right"):
            self.facade_texs[side_k].use(location=3)
            self.prog_facade["u_tex_facade"].value = 3
            self.facade_vaos[side_k].render(moderngl.TRIANGLES)

        if self.overpass_vao is not None and self.overpass_tex is not None:
            self.overpass_tex.use(location=3)
            self.prog_facade["u_tex_facade"].value = 3
            self.overpass_vao.render(moderngl.TRIANGLES)

        # 3. Dual-Layer Asphalt Contact & Ambient-Occlusion Shadows under Vehicles, Trees & Bikes
        self.ctx.depth_mask = False
        sh_dims = {
            "sedan": (1.24, 2.56), "suv": (1.32, 2.68), "truck": (1.54, 3.68),
            "bus": (1.70, 5.18), "rider": (0.56, 1.10), "pedestrian": (0.40, 0.40),
        }
        for obj in active_objs:
            d_sh = sh_dims.get(obj["cls"], (1.1, 2.2))
            self._draw_shadow(vp_bytes, obj["xw"], obj["zw"], obj["yaw"], d_sh[0], d_sh[1], 0.72)
        for tx, tz in self.avenue_trees:
            if abs(tz - ez) < 95.0:
                self._draw_shadow(vp_bytes, tx, tz, 0.0, 0.72, 0.72, 0.40)
        for bx, bz, byaw, _ in self.sidewalk_bikes:
            if abs(bz - ez) < 78.0:
                self._draw_shadow(vp_bytes, bx, bz, byaw, 0.34, 0.75, 0.44)
        self.ctx.depth_mask = True

        # 4. Masked Real-Camera Photo Vehicles + 11.5m Winter Avenue Trees + Sidewalk Shared Bikes
        self.tex_veh_atlas.use(location=4)
        self.prog_veh["u_veh_atlas"].value = 4
        self.prog_veh["u_vp"].write(vp_bytes)
        self.prog_veh["u_eye_pos"].value = tuple(float(v) for v in eye_w)
        self.prog_veh["u_ego_pos"].value = (ex, 0.0, ez)
        self.prog_veh["u_fog_col"].value = self.fog_col
        self.prog_veh["u_fog_start"].value = self.fog_start
        self.prog_veh["u_fog_end"].value = self.fog_end

        # A) 11.5m Beijing Winter Scholar Trees along `+-10.3m` curb tree-pits
        self.prog_veh["u_slot"].value = -1
        self.prog_veh["u_face_flags"].value = (0.0, 0.0, 0.0)
        self.prog_veh["u_veh_dims"].value = (1.0, 1.0, 1.0)
        for t_idx, (tx, tz) in enumerate(self.avenue_trees):
            if math.hypot(tx - ex, tz - ez) > 105.0 or math.hypot(tx - eye_w[0], tz - eye_w[2]) < 7.2:
                continue
            tyaw = (t_idx * 1.618) % (2.0 * math.pi)
            hsc = 0.92 + 0.18 * ((t_idx * 7) % 5) / 4.0
            m_t = mat4_pos_yaw_scale(tx, 0.0, tz, tyaw, 0.92, hsc, 0.92)
            self.prog_veh["u_model"].write(m_t.T.astype(np.float32).tobytes())
            self._set_veh_mat(3.0, (0.31, 0.285, 0.265), metallic=0.0, roughness=0.92, clearcoat=0.0)
            self.veh_vaos["winter_tree"]["trunk"].render(moderngl.TRIANGLES)

        # B) Parked Meituan Yellow & Hellobike Blue Shared Bicycles on 5m Beijing Sidewalks
        for bx, bz, byaw, bcol in self.sidewalk_bikes:
            if abs(bz - ez) > 78.0:
                continue
            mb = mat4_pos_yaw_scale(bx, 0.0, bz, byaw)
            self.prog_veh["u_model"].write(mb.T.astype(np.float32).tobytes())
            self._set_veh_mat(2.0, bcol, metallic=0.25, roughness=0.28, clearcoat=0.65)
            self.veh_vaos["shared_bike"]["body"].render(moderngl.TRIANGLES)
            self._set_veh_mat(2.0, (0.11, 0.12, 0.14), metallic=0.10, roughness=0.75, clearcoat=0.10)
            self.veh_vaos["shared_bike"]["trim"].render(moderngl.TRIANGLES)

        # C) All Tracked Real Vehicles (Masked Real-Camera Photo + Street-Horizon IBL Clearcoat!)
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
                # Calibrate raw bbox-median RGB (which includes dark windows/tires) back to true automotive paint albedo!
                if sat_c < 0.085:
                    if lum_c >= 0.49:
                        paint_col = (0.91, 0.92, 0.94)   # Pearl White (matches lead white BYD SUV in FRONT CAM!)
                    elif lum_c >= 0.40:
                        paint_col = (0.72, 0.74, 0.77)   # Bright Metallic Silver
                    elif lum_c >= 0.30:
                        paint_col = (0.43, 0.45, 0.48)   # Gunmetal Gray Metallic
                    else:
                        paint_col = (0.11, 0.12, 0.14)   # Obsidian Black Metallic
                else:
                    # Chromatic paint (taxi gold, burgundy, blue, brown box truck): restore vivid automotive clearcoat albedo
                    gain_c = min(1.42, max(1.12, 0.58 / max(lum_c, 0.18)))
                    mean_c = (r_c + g_c + b_c) / 3.0
                    rc2 = mean_c * gain_c + (r_c - mean_c) * 1.45
                    gc2 = mean_c * gain_c + (g_c - mean_c) * 1.45
                    bc2 = mean_c * gain_c + (b_c - mean_c) * 1.45
                    paint_col = (
                        float(np.clip(rc2, 0.08, 0.94)),
                        float(np.clip(gc2, 0.08, 0.94)),
                        float(np.clip(bc2, 0.08, 0.95)),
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

                self._set_veh_mat(0.0, paint_col, metallic=0.34, roughness=0.16, clearcoat=0.96)
                vaos["body"].render(moderngl.TRIANGLES)

                self._set_veh_mat(1.0, (0.045, 0.062, 0.092), metallic=0.15, roughness=0.04, clearcoat=1.0)
                vaos["glass"].render(moderngl.TRIANGLES)

                self.prog_veh["u_slot"].value = -1
                self.prog_veh["u_face_flags"].value = (0.0, 0.0, 0.0)
                if "trim" in vaos:
                    self._set_veh_mat(2.0, (0.075, 0.080, 0.090), metallic=0.24, roughness=0.36, clearcoat=0.28)
                    vaos["trim"].render(moderngl.TRIANGLES)
                self._set_veh_mat(2.0, (0.08, 0.085, 0.095), metallic=0.02, roughness=0.84, clearcoat=0.0)
                vaos["wheels"].render(moderngl.TRIANGLES)
                if "rims" in vaos:
                    self._set_veh_mat(2.0, (0.62, 0.65, 0.70), metallic=0.86, roughness=0.18, clearcoat=0.70)
                    vaos["rims"].render(moderngl.TRIANGLES)

                if "headlights" in vaos:
                    self._set_veh_mat(2.0, (0.95, 0.98, 1.00), metallic=0.10, roughness=0.10, clearcoat=0.85, emissive=(0.72, 0.78, 0.94))
                    vaos["headlights"].render(moderngl.TRIANGLES)

                brk_em = (2.15, 0.10, 0.05) if obj["braking"] else (0.56, 0.04, 0.03)
                self._set_veh_mat(2.0, (0.64, 0.05, 0.04), emissive=brk_em)
                vaos["taillights"].render(moderngl.TRIANGLES)

                if "plate" in vaos:
                    is_ev = (int(obj["id"]) % 3 == 0)
                    p_col = (0.18, 0.70, 0.36) if is_ev else (0.11, 0.28, 0.68)
                    self._set_veh_mat(2.0, p_col, metallic=0.08, roughness=0.35, clearcoat=0.30)
                    vaos["plate"].render(moderngl.TRIANGLES)

            elif cls == "rider":
                self.prog_veh["u_slot"].value = -1
                self.prog_veh["u_face_flags"].value = (0.0, 0.0, 0.0)
                rid = int(obj["id"])
                j_col = (0.88, 0.68, 0.08) if (rid % 4 == 0) else ((0.15, 0.23, 0.37) if (rid % 2 == 0) else (0.20, 0.21, 0.24))
                self._set_veh_mat(2.0, j_col, metallic=0.08, roughness=0.50, clearcoat=0.18)
                vaos["body"].render(moderngl.TRIANGLES)
                if "trim" in vaos:
                    self._set_veh_mat(2.0, (0.11, 0.12, 0.14), metallic=0.15, roughness=0.35, clearcoat=0.38)
                    vaos["trim"].render(moderngl.TRIANGLES)
                self._set_veh_mat(2.0, (0.09, 0.095, 0.105), metallic=0.0, roughness=0.85, clearcoat=0.0)
                vaos["wheels"].render(moderngl.TRIANGLES)
                self._set_veh_mat(2.0, (0.76, 0.10, 0.08), emissive=(0.65, 0.06, 0.04))
                vaos["taillights"].render(moderngl.TRIANGLES)

            elif cls == "pedestrian":
                self.prog_veh["u_slot"].value = -1
                self.prog_veh["u_face_flags"].value = (0.0, 0.0, 0.0)
                self._set_veh_mat(2.0, paint_col, metallic=0.03, roughness=0.72, clearcoat=0.06)
                vaos["body"].render(moderngl.TRIANGLES)
                if "trim" in vaos:
                    self._set_veh_mat(2.0, (0.11, 0.12, 0.14), metallic=0.02, roughness=0.78, clearcoat=0.05)
                    vaos["trim"].render(moderngl.TRIANGLES)

        rgba = np.frombuffer(self.tex_col.read(), dtype=np.uint8).reshape((self.height, self.width, 4))
        rgb = np.flipud(rgba[:, :, :3]).astype(np.float32) / 255.0
        z_cam = self._read_linear_depth(near, far)
        return rgb, z_cam

    def render_ego(
        self,
        ef: dict,
        dt: float,
        eye_w: Tuple[float, float, float],
        tgt_w: Tuple[float, float, float],
        fov_y_deg: float,
        near: float = 0.45,
        far: float = 260.0,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Render Hero Deep Blue Metallic Model Y with full Street-Horizon IBL Clearcoat & Smoked Glass!"""
        ex, ez, psi = float(ef["ex"]), float(ef["ez"]), float(ef["psi"])
        t_sec = float(ef["t"])
        self.wheel_spin_rad += (float(ef["v"]) * dt) / 0.345
        delta_rad = -math.radians(float(ef["steer"]) / self.steer_ratio)

        proj = mat4_perspective(fov_y_deg, self.width / float(self.height), near, far)
        view = mat4_look_at(eye_w, tgt_w)
        vp = proj @ view
        vp_bytes = vp.T.astype(np.float32).tobytes()

        self.fbo.use()
        self.ctx.viewport = (0, 0, self.width, self.height)
        self.ctx.enable(moderngl.DEPTH_TEST)
        self.ctx.depth_mask = True
        self.ctx.enable(moderngl.BLEND)
        self.ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
        self.ctx.clear(0.0, 0.0, 0.0, 0.0, depth=1.0)

        # Soft dual-layer contact shadow under Hero Blue Model Y
        self.ctx.depth_mask = False
        m_sh = mat4_pos_yaw_scale(ex, 0.015, ez, psi, 1.36, 1.0, 2.80)
        self.prog_shd["u_vp"].write(vp_bytes)
        self.prog_shd["u_model"].write(m_sh.T.astype(np.float32).tobytes())
        self.prog_shd["u_color"].value = (0.025, 0.030, 0.042)
        self.prog_shd["u_strength"].value = 0.78
        self.prog_shd["u_ring_mode"].value = 0.0
        self.vao_shd.render(moderngl.TRIANGLES)
        self.ctx.depth_mask = True

        self.prog_veh["u_vp"].write(vp_bytes)
        self.prog_veh["u_eye_pos"].value = tuple(float(v) for v in eye_w)
        self.prog_veh["u_ego_pos"].value = (ex, 0.0, ez)
        self.prog_veh["u_fog_col"].value = self.fog_col
        self.prog_veh["u_fog_start"].value = 120.0
        self.prog_veh["u_fog_end"].value = 240.0
        self.prog_veh["u_slot"].value = -1
        self.prog_veh["u_face_flags"].value = (0.0, 0.0, 0.0)
        self.prog_veh["u_veh_dims"].value = (1.92, 1.62, 4.75)

        for _, (lx, ly, lz, side_sign, is_front) in self.tesla["wheel_positions"].items():
            sk = "left" if side_sign > 0 else "right"
            m_w = mat4_wheel_in_world(ex, ez, psi, lx, ly, lz, delta_rad if is_front else 0.0, self.wheel_spin_rad)
            self.prog_veh["u_model"].write(m_w.T.astype(np.float32).tobytes())
            self._set_veh_mat(2.0, (0.075, 0.080, 0.090), metallic=0.0, roughness=0.82, clearcoat=0.0)
            self.wheel_vaos[sk]["tire"].render(moderngl.TRIANGLES)
            self._set_veh_mat(2.0, (0.20, 0.22, 0.26), metallic=0.86, roughness=0.22, clearcoat=0.68)
            self.wheel_vaos[sk]["rim"].render(moderngl.TRIANGLES)
            self._set_veh_mat(2.0, (0.76, 0.10, 0.10), metallic=0.35, roughness=0.28, clearcoat=0.72)
            self.wheel_vaos[sk]["caliper"].render(moderngl.TRIANGLES)

        blink_wave = 1.0 if (math.sin(t_sec * 2.0 * math.pi * 1.65) > -0.1) else 0.0
        bl_on = (ef.get("bL", 0) == 1 and blink_wave > 0.5)
        br_on = (ef.get("bR", 0) == 1 and blink_wave > 0.5)
        brk_on = (ef.get("brk", 0) == 1)

        m_ego = mat4_pos_yaw_scale(ex, 0.0, ez, psi)
        self.prog_veh["u_model"].write(m_ego.T.astype(np.float32).tobytes())
        # Authentic Tesla Deep Blue Metallic (`PPSB`) with Street-Horizon IBL Clearcoat + Smoked Panoramic Glass!
        ego_mats = {
            "trim":       (2.0, (0.062, 0.068, 0.078), 0.24, 0.34, 0.32, (0.0, 0.0, 0.0)),
            "plate":      (2.0, (0.17, 0.68, 0.35),    0.08, 0.34, 0.30, (0.01, 0.04, 0.02)),
            "body":       (2.0, (0.042, 0.152, 0.425), 0.62, 0.15, 1.00, (0.004, 0.015, 0.048)),
            "glass":      (1.0, (0.040, 0.058, 0.090), 0.18, 0.04, 1.00, (0.0, 0.0, 0.0)),
            "headlights": (2.0, (0.95, 0.98, 1.00),    0.10, 0.10, 0.90, (1.15, 1.25, 1.45)),
            "taillights": (2.0, (0.60, 0.04, 0.04),    0.10, 0.14, 0.85, (2.10, 0.10, 0.05) if brk_on else (0.72, 0.04, 0.03)),
            "blinker_l":  (2.0, (0.96, 0.55, 0.05) if bl_on else (0.24, 0.16, 0.06), 0.10, 0.15, 0.70, (2.1, 1.05, 0.05) if bl_on else (0.0, 0.0, 0.0)),
            "blinker_r":  (2.0, (0.96, 0.55, 0.05) if br_on else (0.24, 0.16, 0.06), 0.10, 0.15, 0.70, (2.1, 1.05, 0.05) if br_on else (0.0, 0.0, 0.0)),
        }
        for pk, (pmode, col, met, rough, cc, em) in ego_mats.items():
            if pk in self.ego_vaos:
                self._set_veh_mat(pmode, col, metallic=met, roughness=rough, clearcoat=cc, emissive=em)
                self.ego_vaos[pk].render(moderngl.TRIANGLES)

        rgba = np.frombuffer(self.tex_col.read(), dtype=np.uint8).reshape((self.height, self.width, 4))
        rgba = np.flipud(rgba).astype(np.float32) / 255.0
        z_cam = self._read_linear_depth(near, far)
        alpha = rgba[:, :, 3]
        rgb = np.where(alpha[:, :, None] > 1e-3, rgba[:, :, :3] / np.maximum(alpha[:, :, None], 1e-3), 0.0)
        return np.clip(rgb, 0.0, 1.0), alpha, z_cam

    def release(self):
        self.ctx.release()


class DifixRestorer:
    """Fast Deterministic Single-Step NVIDIA Difix3D+ @ Native 1280x720 HD (~210ms/frame in 1-view mode)."""

    def __init__(self, model_dir: str, device: str = "cuda", use_fp16: bool = True):
        self.device = torch.device(device)
        self.dtype = torch.float16 if use_fp16 else torch.float32

        unet_py = os.path.join(model_dir, "unet", "unet_2d_condition.py")
        if os.path.exists(unet_py):
            txt = open(unet_py, "r", encoding="utf-8").read()
            old_line = "num_views = 2   # Assuming 2 views for simplicity, can be parameterized later"
            new_line = "num_views = 2 if (hidden_states.shape[0] % 2 == 0) else 1"
            if old_line in txt:
                with open(unet_py, "w", encoding="utf-8") as f:
                    f.write(txt.replace(old_line, new_line))

        from pipeline_difix import DifixPipeline

        self.pipe = DifixPipeline.from_pretrained(
            model_dir,
            trust_remote_code=True,
            local_files_only=True,
            torch_dtype=self.dtype,
            safety_checker=None,
            requires_safety_checker=False,
        ).to(self.device)
        self.pipe.set_progress_bar_config(disable=True)
        self.pipe.vae.decoder.gamma = 0.56
        n_merged = merge_difix_lora_layers(self.pipe)
        if n_merged > 0:
            print(f"[ORV-FastDifix] Merged {n_merged} PEFT LoRA layers into Difix3D+ base weights!", flush=True)

        with torch.inference_mode():
            self.prompt_embeds, _ = self.pipe.encode_prompt(
                "remove degradation",
                self.device,
                1,
                False,
            )

    @torch.inference_mode()
    def restore(
        self,
        render_rgb_u8: np.ndarray,
        ref_rgb_u8: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        h, w = render_rgb_u8.shape[:2]
        pil_in = Image.fromarray(render_rgb_u8)
        img_t = self.pipe.image_processor.preprocess(pil_in, height=h, width=w).to(device=self.device, dtype=self.dtype)

        if ref_rgb_u8 is not None:
            pil_ref = Image.fromarray(ref_rgb_u8)
            ref_t = self.pipe.image_processor.preprocess(pil_ref, height=h, width=w).to(device=self.device, dtype=self.dtype)
            enc_in = torch.cat([img_t, ref_t], dim=0)
            pe = torch.cat([self.prompt_embeds, self.prompt_embeds], dim=0)
        else:
            enc_in = img_t
            pe = self.prompt_embeds

        post = self.pipe.vae.encode(enc_in).latent_dist
        latents = post.mean * self.pipe.vae.config.scaling_factor

        self.pipe.scheduler.set_timesteps(timesteps=[199], device=self.device)
        t = self.pipe.scheduler.timesteps[0]
        scaled_in = self.pipe.scheduler.scale_model_input(latents, t)
        noise_pred = self.pipe.unet(scaled_in, t, encoder_hidden_states=pe, return_dict=False)[0]
        denoised = self.pipe.scheduler.step(noise_pred, t, latents, return_dict=False)[0]

        lat_0 = denoised[:1]
        self.pipe.vae.decoder.incoming_skip_acts = [act[:1] for act in self.pipe.vae.encoder.current_down_blocks]
        dec = self.pipe.vae.decode(lat_0 / self.pipe.vae.config.scaling_factor, return_dict=False)[0]
        out = ((dec[0].float().clamp(-1.0, 1.0) * 0.5 + 0.5) * 255.0).round().to(torch.uint8)
        return out.permute(1, 2, 0).cpu().numpy()


class FSD15WorldRenderer4DGS:
    """
    End-to-End Photorealistic V2 Renderer:
      - 2560x1440 SSAA OpenGL Manifold -> Crisp Sub-Pixel 1920x1080 Base
      - 1280x720 4DGS Volumetric Sidewalk Splatting + 1-Step NVIDIA Difix3D+ Neural Harmonization
      - Detail-Preserving Frequency Fusion (100% Difix3D+ Lighting/Splat Cohesion + Native 1080p SSAA Sharpness!)
    """

    def __init__(
        self,
        scene_json_path: str,
        gs4d_npz_path: str,
        calib_path: str,
        difix_dir: Optional[str] = None,
        hd_meta_path: Optional[str] = None,
        render_w: int = 1280,
        render_h: int = 720,
        out_w: int = 1920,
        out_h: int = 1080,
        ssaa_w: int = 2560,
        ssaa_h: int = 1440,
    ):
        self.device = torch.device("cuda")
        self.render_w = render_w
        self.render_h = render_h
        self.out_w = out_w
        self.out_h = out_h
        self.ssaa_w = ssaa_w
        self.ssaa_h = ssaa_h

        root_dir = os.path.dirname(os.path.dirname(os.path.abspath(scene_json_path)))
        req_scene_base = os.path.basename(os.path.abspath(scene_json_path))
        req_scene_stem = os.path.splitext(req_scene_base)[0]
        hd_meta = None
        if hd_meta_path is None:
            scoped_meta = os.path.join(root_dir, "output", "hd_rebake", f"{req_scene_stem}_hd_rebake_meta.json")
            cand_meta = scoped_meta if os.path.exists(scoped_meta) else os.path.join(root_dir, "output", "hd_rebake", "hd_rebake_meta.json")
            if os.path.exists(cand_meta):
                with open(cand_meta, "r", encoding="utf-8") as mf:
                    cand_obj = json.load(mf)
                meta_src = os.path.basename(cand_obj.get("source_scene_json", "real3d_city_jiaoda_mesh_scene.json"))
                if meta_src == req_scene_base:
                    hd_meta = cand_obj
        elif hd_meta_path.lower() != "none" and os.path.exists(hd_meta_path):
            with open(hd_meta_path, "r", encoding="utf-8") as mf:
                hd_meta = json.load(mf)
        if hd_meta:
            print(f"[FSD15-HD-V2] Loaded Single-Best-View 8K Facades + 240m Road + Masked Real-Vehicle Mega-Atlas ({len(hd_meta.get('vehicle_slots', {}))} cars!)", flush=True)

        asset_dir = os.path.dirname(os.path.abspath(scene_json_path))
        with open(scene_json_path, "r", encoding="utf-8") as f:
            self.scene = json.load(f)
        with open(calib_path, "r", encoding="utf-8") as f:
            self.calib = json.load(f)
        self.calib["cameras"]["left_repeater"]["pitch_deg"] = -10.4

        self.rig = RectifiedCameraRig(self.calib, rect_w=640, rect_h=480)
        self.fps = float(self.scene["meta"]["fps"])

        data = np.load(gs4d_npz_path, allow_pickle=False)
        st_p = data["st_pos"]
        st_c = data["st_rgb"]
        st_s = data["st_scl"]
        st_q = data["st_q"]
        st_o = data["st_opa"]

        # Keep clean ground-level sidewalk & curbside props (`0.20m < y < 2.6m`, `|x| > 8.2m`),
        # preventing old narrow-wall (`10.6m`) residual Gaussians from floating in the widened 5m sidewalk airspace!
        keep_props = (st_p[:, 1] < 2.55) & (np.abs(st_p[:, 0]) > 8.4) & (np.abs(st_p[:, 0]) < 14.2)
        st_p, st_c, st_s, st_q, st_o = st_p[keep_props], st_c[keep_props], st_s[keep_props], st_q[keep_props], st_o[keep_props]

        self.st_pos = torch.from_numpy(st_p).to(self.device)
        self.st_rgb = torch.from_numpy(st_c).to(self.device)
        self.st_scl = torch.from_numpy(st_s).to(self.device)
        self.st_q = torch.from_numpy(st_q).to(self.device)
        self.st_opa = torch.from_numpy(st_o).to(self.device)

        self.actor_nodes = json.loads(str(data["actors_json"]))

        self.manifold_gl = FSD15HybridManifoldGL(
            scene=self.scene,
            asset_dir=asset_dir,
            hd_meta=hd_meta,
            width=ssaa_w,
            height=ssaa_h,
            steer_ratio=float(self.calib["vehicle"].get("steering_ratio", 14.5)),
        )
        self.difix = DifixRestorer(difix_dir, device="cuda", use_fp16=True) if (difix_dir and os.path.exists(difix_dir)) else None
        self.temporal_stab = TemporalStabilizer3D(self.device)
        self._prev_objs_by_id: Optional[Dict[int, dict]] = None

        font_candidates = [
            r"C:\Windows\Fonts\msyhbd.ttc",
            r"C:\Windows\Fonts\msyh.ttc",
            r"C:\Windows\Fonts\segoeui.ttf",
        ]
        fp = next((p for p in font_candidates if os.path.exists(p)), None)
        self.font_spd = ImageFont.truetype(fp, 44) if fp else ImageFont.load_default()
        self.font_sub = ImageFont.truetype(fp, 17) if fp else ImageFont.load_default()
        self.font_tag = ImageFont.truetype(fp, 15) if fp else ImageFont.load_default()

    def _draw_depth_occluded_path_carpet(
        self,
        img_bgr: np.ndarray,
        depth_4dgs: np.ndarray,
        ego_alpha: np.ndarray,
        cam: dict,
        ego_idx: int,
    ) -> np.ndarray:
        H, W = img_bgr.shape[:2]
        ego_frames = self.scene["ego_frames"]
        ef = ego_frames[ego_idx]
        ex, ez = float(ef["ex"]), float(ef["ez"])

        pts_world = []
        dist_acc = 0.0
        px_prev, pz_prev = ex, ez
        for j in range(ego_idx, min(len(ego_frames), ego_idx + 150), 2):
            ej = ego_frames[j]
            dd = math.hypot(ej["ex"] - px_prev, ej["ez"] - pz_prev)
            dist_acc += dd
            px_prev, pz_prev = ej["ex"], ej["ez"]
            if dist_acc >= 2.65:
                pts_world.append((float(ej["ex"]), float(ej["ez"]), float(ej["psi"]), dist_acc))
            if dist_acc >= 24.0:
                break

        if len(pts_world) < 3:
            return img_bgr

        pos_w = cam["pos_w"]
        r_w, d_w, f_w = cam["r_w"], cam["d_w"], cam["f_w"]
        fx, fy, cx, cy = cam["fx"], cam["fy"], cam["cx"], cam["cy"]

        def _proj(xw, yw, zw):
            rel = np.array([xw - pos_w[0], yw - pos_w[1], zw - pos_w[2]], dtype=np.float32)
            zc = float(np.dot(rel, f_w))
            if zc <= 0.5:
                return None
            u = cx + fx * (float(np.dot(rel, r_w)) / zc)
            v = cy + fy * (float(np.dot(rel, d_w)) / zc)
            return (int(round(u)), int(round(v)), zc)

        carpet = np.zeros((H, W, 3), dtype=np.float32)
        chev = np.zeros((H, W, 3), dtype=np.float32)
        z_carpet = np.full((H, W), 999.0, dtype=np.float32)

        for k in range(len(pts_world) - 1):
            x0, z0, p0, d0 = pts_world[k]
            x1, z1, p1, d1 = pts_world[k + 1]
            c0, s0 = math.cos(p0), math.sin(p0)
            c1, s1 = math.cos(p1), math.sin(p1)
            hw0 = 0.72 * (1.0 - 0.22 * min(1.0, (d0 - 2.6) / 21.0))
            hw1 = 0.72 * (1.0 - 0.22 * min(1.0, (d1 - 2.6) / 21.0))

            q0 = _proj(x0 + hw0 * c0, 0.035, z0 - hw0 * s0)
            q1 = _proj(x0 - hw0 * c0, 0.035, z0 + hw0 * s0)
            q2 = _proj(x1 - hw1 * c1, 0.035, z1 + hw1 * s1)
            q3 = _proj(x1 + hw1 * c1, 0.035, z1 - hw1 * s1)
            if not (q0 and q1 and q2 and q3):
                continue

            fade_d = float(np.clip(1.0 - (d0 - 15.0) / 9.5, 0.12, 1.0)) * float(np.clip((d0 - 2.5) / 1.4, 0.25, 1.0))
            poly = np.array([[q0[0], q0[1]], [q1[0], q1[1]], [q2[0], q2[1]], [q3[0], q3[1]]], dtype=np.int32)
            cv2.fillConvexPoly(carpet, poly, (255.0 * fade_d, 156.0 * fade_d, 36.0 * fade_d), cv2.LINE_AA)
            z_mean = 0.25 * (q0[2] + q1[2] + q2[2] + q3[2])
            m_seg = np.zeros((H, W), dtype=np.uint8)
            cv2.fillConvexPoly(m_seg, poly, 1)
            z_carpet = np.where(m_seg > 0, np.minimum(z_carpet, z_mean), z_carpet)

        phase = (float(ef["t"]) * 3.6) % 3.2
        for target_d in np.arange(3.4 + phase, 19.5, 3.2):
            best_p = min(pts_world, key=lambda item: abs(item[3] - target_d))
            if abs(best_p[3] - target_d) > 1.2:
                continue
            xc, zc_w, pc, dc = best_p
            cc_p, sc_p = math.cos(pc), math.sin(pc)
            hw = 0.42 * (1.0 - 0.20 * min(1.0, (dc - 3.0) / 18.0))
            pt_tip = _proj(xc + 0.95 * sc_p, 0.055, zc_w + 0.95 * cc_p)
            pt_l = _proj(xc + hw * cc_p, 0.055, zc_w - hw * sc_p)
            pt_r = _proj(xc - hw * cc_p, 0.055, zc_w + hw * sc_p)
            if pt_tip and pt_l and pt_r:
                fd = float(np.clip(1.0 - (dc - 14.0) / 7.5, 0.15, 0.95))
                pts_c = np.array([[pt_l[0], pt_l[1]], [pt_tip[0], pt_tip[1]], [pt_r[0], pt_r[1]]], dtype=np.int32)
                cv2.polylines(chev, [pts_c], False, (255.0 * fd, 236.0 * fd, 195.0 * fd), max(3, int(round(3.5 * W / 1920.0))), cv2.LINE_AA)

        occ_ok = ((z_carpet <= depth_4dgs + 0.22) & (ego_alpha < 0.25)).astype(np.float32)
        occ_ok = cv2.GaussianBlur(occ_ok, (7, 7), 1.6)

        k_glow = max(21, int(round(25 * W / 1920.0)) | 1)
        glow = cv2.GaussianBlur(carpet, (k_glow, k_glow), 7.0 * W / 1920.0)

        out = img_bgr.astype(np.float32)
        a_car = (carpet.max(axis=2) / 255.0) * 0.36 * occ_ok
        a_glw = (glow.max(axis=2) / 255.0) * 0.22 * occ_ok
        a_chv = (chev.max(axis=2) / 255.0) * 0.74 * occ_ok

        out = out * (1.0 - a_glw[:, :, None] * 0.35) + glow * a_glw[:, :, None]
        out = out * (1.0 - a_car[:, :, None] * 0.50) + carpet * a_car[:, :, None]
        out = out * (1.0 - a_chv[:, :, None]) + chev * a_chv[:, :, None]
        return np.clip(out, 0, 255).astype(np.uint8)

    def _draw_minimalist_fsd15_ui(
        self,
        img_bgr: np.ndarray,
        ef: dict,
        raw_frs: Optional[Dict[str, np.ndarray]] = None,
        show_compact_4cam: bool = False,
    ) -> np.ndarray:
        H, W = img_bgr.shape[:2]
        out = img_bgr.copy()

        px0, py0, pw, ph = 28, 24, 340, 74
        roi = out[py0 : py0 + ph, px0 : px0 + pw].astype(np.float32)
        blur_roi = cv2.GaussianBlur(roi, (21, 21), 6.0)
        glass = np.clip(blur_roi * 0.52 + np.array([34.0, 30.0, 28.0], np.float32) * 0.48, 0, 255).astype(np.uint8)

        mask_pill = np.zeros((ph, pw), dtype=np.uint8)
        r = 20
        cv2.rectangle(mask_pill, (r, 0), (pw - r, ph), 255, -1)
        cv2.rectangle(mask_pill, (0, r), (pw, ph - r), 255, -1)
        for cx_c, cy_c in ((r, r), (pw - r, r), (r, ph - r), (pw - r, ph - r)):
            cv2.circle(mask_pill, (cx_c, cy_c), r, 255, -1, cv2.LINE_AA)

        m_f = cv2.GaussianBlur(mask_pill.astype(np.float32) / 255.0, (3, 3), 0.7)[:, :, None]
        out[py0 : py0 + ph, px0 : px0 + pw] = np.clip(roi * (1.0 - m_f) + glass * m_f, 0, 255).astype(np.uint8)

        pil = Image.fromarray(cv2.cvtColor(out, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil)
        spd_kmh = int(round(abs(float(ef["v"])) * 3.6))
        draw.text((px0 + 20, py0 + 8), f"{spd_kmh}", font=self.font_spd, fill=(248, 250, 255))
        spd_w = draw.textlength(f"{spd_kmh}", font=self.font_spd)
        draw.text((px0 + 24 + int(spd_w), py0 + 16), "km/h", font=self.font_tag, fill=(182, 192, 208))
        draw.text((px0 + 24 + int(spd_w), py0 + 36), "P R N", font=self.font_tag, fill=(120, 130, 145))
        prn_w = draw.textlength("P R N ", font=self.font_tag)
        draw.text((px0 + 24 + int(spd_w + prn_w), py0 + 36), "D", font=self.font_tag, fill=(58, 160, 255))

        bx, by = px0 + 188, py0 + 15
        draw.rounded_rectangle([bx, by, bx + 134, by + 24], radius=12, fill=(26, 118, 232))
        draw.text((bx + 12, by + 3), "FSD v15 · 实景", font=self.font_tag, fill=(250, 252, 255))
        draw.text((bx + 4, py0 + 44), "北京 · 交大东路", font=self.font_sub, fill=(224, 230, 240))

        out = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)

        if show_compact_4cam and raw_frs is not None:
            tw, th = 148, 110
            pad = 6
            strip_w = tw * 2 + pad * 3
            strip_h = th * 2 + pad * 3 + 20
            sx0 = W - strip_w - 24
            sy0 = 24
            sub_bg = out[sy0 : sy0 + strip_h, sx0 : sx0 + strip_w].astype(np.float32)
            out[sy0 : sy0 + strip_h, sx0 : sx0 + strip_w] = np.clip(sub_bg * 0.35 + 18.0, 0, 255).astype(np.uint8)
            cv2.putText(out, "TESLACAM 4-CAM LIVE GT", (sx0 + 10, sy0 + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (215, 225, 240), 1, cv2.LINE_AA)
            cams = [("front", "FRONT"), ("back", "BACK"), ("left_repeater", "LEFT"), ("right_repeater", "RIGHT")]
            for idx, (ck, lbl) in enumerate(cams):
                rr, cc = idx // 2, idx % 2
                tx = sx0 + pad + cc * (tw + pad)
                ty = sy0 + 22 + rr * (th + pad)
                tile = cv2.resize(self.rig.rectify_frame(ck, raw_frs[ck]), (tw, th), interpolation=cv2.INTER_AREA)
                cv2.putText(tile, lbl, (6, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (80, 230, 255), 1, cv2.LINE_AA)
                out[ty : ty + th, tx : tx + tw] = tile

        return out

    @torch.inference_mode()
    def render_frame_pair(
        self,
        ego_idx: int,
        raw_frs: Optional[Dict[str, np.ndarray]] = None,
        use_difix: bool = True,
        use_ref_mosaic: bool = False,
        show_compact_4cam: bool = False,
    ) -> Dict[str, np.ndarray]:
        ego_frames = self.scene["ego_frames"]
        ef = ego_frames[ego_idx]
        ex, ez, psi = float(ef["ex"]), float(ef["ez"]), float(ef["psi"])
        dt = 1.0 / self.fps

        eye_l, tgt_l, fov_y = compute_fsd15_drone_camera(ego_frames, ego_idx)
        c, s = math.cos(psi), math.sin(psi)
        eye_w = (ex + eye_l[0] * c + eye_l[2] * s, eye_l[1], ez - eye_l[0] * s + eye_l[2] * c)
        tgt_w = (ex + tgt_l[0] * c + tgt_l[2] * s, tgt_l[1], ez - tgt_l[0] * s + tgt_l[2] * c)

        # 1. Query exact 4D parked & moving real actors
        active_objs = query_4d_actors_at_frame(self.actor_nodes, int(ef["f"]), ex, ez, psi)

        # 2. Render 2560x1440 SSAA Street Manifold + Hero Deep Blue Model Y
        base_ssaa_rgb, base_ssaa_z = self.manifold_gl.render_base_and_real_actors(ef, active_objs, eye_w, tgt_w, fov_y)
        ego_ssaa_rgb, ego_ssaa_a, ego_ssaa_z = self.manifold_gl.render_ego(ef, dt, eye_w, tgt_w, fov_y)

        # Composite Hero Model Y at 2560x1440 SSAA first, then downsample cleanly to 1920x1080 (sub-pixel anti-aliased!)
        vis_ego_ssaa = np.where(ego_ssaa_z < base_ssaa_z + 0.18, ego_ssaa_a, 0.0)[:, :, None]
        ssaa_comp_f = base_ssaa_rgb * (1.0 - vis_ego_ssaa) + ego_ssaa_rgb * vis_ego_ssaa
        ssaa_1080_rgb = cv2.resize(np.clip(ssaa_comp_f * 255.0, 0, 255).astype(np.uint8), (self.out_w, self.out_h), interpolation=cv2.INTER_AREA)

        # Downsample base to 1280x720 for fast 4DGS sidewalk splatting + 1-Step Difix3D+ neural harmonization
        base_720_rgb = cv2.resize(base_ssaa_rgb, (self.render_w, self.render_h), interpolation=cv2.INTER_AREA)
        base_720_z = cv2.resize(base_ssaa_z, (self.render_w, self.render_h), interpolation=cv2.INTER_NEAREST)

        base_rgb_t = torch.from_numpy(np.transpose(base_720_rgb, (2, 0, 1))).to(self.device)
        base_z_t = torch.from_numpy(base_720_z).to(self.device)

        cam_low = build_drone_camera_dict(eye_w, tgt_w, fov_y, self.render_w, self.render_h)
        rgb_t, alpha_gs_t, dep_t = rasterize_gaussians_cuda(
            self.st_pos,
            self.st_scl,
            self.st_q,
            self.st_opa,
            self.st_rgb,
            cam_low,
            bg_image=base_rgb_t,
            bg_depth_map=base_z_t,
            tile_size=8,
            k_per_tile=128,
            max_rad_px=38,
            near_z=6.5,
            far_z=240.0,
        )
        gs_rgb = np.transpose(rgb_t.cpu().numpy(), (1, 2, 0))
        gs_alpha = alpha_gs_t[0].cpu().numpy()
        gs_dep = dep_t[0].cpu().numpy()

        ego_720_rgb = cv2.resize(ego_ssaa_rgb, (self.render_w, self.render_h), interpolation=cv2.INTER_AREA)
        ego_720_a = cv2.resize(ego_ssaa_a, (self.render_w, self.render_h), interpolation=cv2.INTER_AREA)
        ego_720_z = cv2.resize(ego_ssaa_z, (self.render_w, self.render_h), interpolation=cv2.INTER_NEAREST)

        vis_ego_720 = np.where(ego_720_z < gs_dep + 0.18, ego_720_a, 0.0)[:, :, None]
        comp_720_u8 = np.clip((gs_rgb * (1.0 - vis_ego_720) + ego_720_rgb * vis_ego_720) * 255.0, 0, 255).round().astype(np.uint8)
        scene_dep_720 = np.where(gs_alpha > 0.35, np.minimum(gs_dep, base_720_z), base_720_z)
        comp_dep_720 = np.where((ego_720_a > 0.35) & (ego_720_z < scene_dep_720 + 0.18), ego_720_z, scene_dep_720)

        # 3. Fused `dashsplat` + `open-reality-view` Post-Render Pipeline:
        #    (a) 3D Motion-Aware Temporal Warp & Causal Feedback Guide (`open-reality-view` TemporalStabilizer3D)
        #    (b) Fast LoRA-Merged Single-Step `NVIDIA Difix3D+` Restoration
        #    (c) Observed `2.34 cm/px` Road Atlas Provenance Put-Back (`dashsplat` clip.py) + 1440p SSAA HF Fusion!
        raw_1080_bgr = cv2.cvtColor(ssaa_1080_rgb, cv2.COLOR_RGB2BGR)
        ego_a_1080 = cv2.resize(vis_ego_ssaa[:, :, 0], (self.out_w, self.out_h), interpolation=cv2.INTER_LINEAR)
        dep_1080 = cv2.resize(comp_dep_720, (self.out_w, self.out_h), interpolation=cv2.INTER_NEAREST)
        cam_hi = build_drone_camera_dict(eye_w, tgt_w, fov_y, self.out_w, self.out_h)

        if use_difix and self.difix is not None:
            dep_720_t = torch.from_numpy(comp_dep_720).to(self.device, torch.float32)
            ego_m_720_t = torch.from_numpy(vis_ego_720[:, :, 0] > 0.5).to(self.device)
            hist_720, valid_720, mover_720 = self.temporal_stab.warp(
                dep_720_t,
                cam_low,
                ef,
                ego_m_720_t,
                active_objs,
                prev_objs_by_id=self._prev_objs_by_id,
                far_z=240.0,
            )

            comp_720_t = torch.from_numpy(comp_720_u8).to(self.device, torch.float32) / 255.0
            guided_720_t = self.temporal_stab.guide(comp_720_t, hist_720, valid_720)
            guided_720_u8 = (guided_720_t.clamp(0.0, 1.0) * 255.0).round().to(torch.uint8).cpu().numpy()

            difix_720_u8 = self.difix.restore(guided_720_u8, ref_rgb_u8=None)
            difix_720_t = torch.from_numpy(difix_720_u8).to(self.device, torch.float32) / 255.0

            # `dashsplat` Provenance Road Put-Back: keep directly photographed 2.34cm/px road markings crisp!
            T_wc_low, K_low = build_cam_pose_and_K(cam_low)
            gs_a_720_t = torch.from_numpy(gs_alpha).to(self.device, torch.float32)
            ego_a_720_t = torch.from_numpy(vis_ego_720[:, :, 0]).to(self.device, torch.float32)
            prov_m_720 = compute_observed_road_provenance_mask(
                dep_720_t, T_wc_low, K_low.to(self.device), gs_a_720_t, ego_a_720_t, far_z=240.0, feather=9
            )
            repaired_720_t = comp_720_t * prov_m_720 + difix_720_t * (1.0 - prov_m_720)

            # `open-reality-view` 3D Motion-Aware TAA Variance-Clamped Stabilization + History Push!
            stab_720_t = self.temporal_stab.blend(repaired_720_t, hist_720, valid_720, mover_720)
            self.temporal_stab.push(stab_720_t)
            self._prev_objs_by_id = {int(o["id"]): o for o in active_objs}

            stab_720_u8 = (stab_720_t.clamp(0.0, 1.0) * 255.0).round().to(torch.uint8).cpu().numpy()
            difix_1080_f = cv2.resize(stab_720_u8, (self.out_w, self.out_h), interpolation=cv2.INTER_LANCZOS4).astype(np.float32)
            ssaa_1080_f = ssaa_1080_rgb.astype(np.float32)

            ssaa_lp = cv2.GaussianBlur(ssaa_1080_f, (0, 0), 1.85)
            ssaa_hf = ssaa_1080_f - ssaa_lp
            gs_cov_1080 = cv2.resize(gs_alpha, (self.out_w, self.out_h), interpolation=cv2.INTER_LINEAR)[:, :, None]
            non_gs = 1.0 - np.clip(gs_cov_1080 * 1.25, 0.0, 0.90)

            fused_1080_f = (difix_1080_f * 0.72 + ssaa_1080_f * 0.28) + ssaa_hf * (0.68 * non_gs)
            ego_mask = cv2.GaussianBlur((ego_a_1080 > 0.55).astype(np.float32), (5, 5), 1.0)[:, :, None]
            fused_1080_f = fused_1080_f * (1.0 - 0.40 * ego_mask) + ssaa_1080_f * (0.40 * ego_mask)

            enh_1080_bgr = cv2.cvtColor(np.clip(fused_1080_f, 0, 255).round().astype(np.uint8), cv2.COLOR_RGB2BGR)
        else:
            enh_1080_bgr = raw_1080_bgr.copy()

        with_carpet = self._draw_depth_occluded_path_carpet(enh_1080_bgr, dep_1080, ego_a_1080, cam_hi, ego_idx)
        final_pure = self._draw_minimalist_fsd15_ui(with_carpet, ef, raw_frs=raw_frs, show_compact_4cam=False)
        final_pip = self._draw_minimalist_fsd15_ui(with_carpet, ef, raw_frs=raw_frs, show_compact_4cam=True) if show_compact_4cam else final_pure

        return {
            "raw_4dgs_bgr": raw_1080_bgr,
            "final_bgr": final_pure,
            "final_pip_bgr": final_pip,
            "n_actors": len(active_objs),
        }

    def release(self):
        self.manifold_gl.release()
