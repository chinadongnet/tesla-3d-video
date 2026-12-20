"""
RTX GPU-Accelerated (ModernGL) Tesla 3D Surround-View Renderer.

Features:
  - GPU Ping-Pong Temporal BEV Ground-Plane Memory ("记忆路面 / 透明底盘")
    warped every frame by exact Tesla SEI bicycle-model ego-motion
  - Smooth Elliptical-Ground + Parabolic-Wall 3D Surround Bowl Mesh
  - Multi-Camera GLSL Projection Shader (Pinhole + Kannala-Brandt Fisheye)
    with calibrated car-body masks, inter-camera exposure equalization,
    seamless angular blending, temporal blind-zone fusion, and matched sky dome
  - High-Poly 3D PBR Pearl White Tesla Model 3/Y with clearcoat reflections,
    panoramic smoked glass, animated spinning & steering wheels, live brake
    lights, pulsing amber turn signals, and toggleable Transparent Chassis mode
  - Dynamic Ackermann Steering Trajectory Arcs + Distance Radar Rings
  - 8x MSAA Offscreen Framebuffer -> direct RGB frame readout for NVENC MP4
"""

import json
import math
from typing import Dict, Tuple
import cv2
import moderngl
import numpy as np

from bev_memory import build_cam_mask, camera_basis
from sei_parser import TelemetryFrame
from tesla_model import build_tesla_model


# =============================================================================
# LINEAR ALGEBRA HELPERS (Column-major OpenGL matrices stored as float32)
# =============================================================================

def mat4_perspective(fov_y_deg: float, aspect: float, near: float, far: float) -> np.ndarray:
    f = 1.0 / math.tan(math.radians(fov_y_deg) * 0.5)
    m = np.zeros((4, 4), dtype=np.float32)
    m[0, 0] = f / aspect
    m[1, 1] = f
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = (2.0 * far * near) / (near - far)
    m[3, 2] = -1.0
    return m


def mat4_look_at(eye, target, up=(0.0, 1.0, 0.0)) -> np.ndarray:
    eye = np.asarray(eye, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    up = np.asarray(up, dtype=np.float64)
    f = target - eye
    f /= np.linalg.norm(f) + 1e-12
    s = np.cross(f, up)
    s /= np.linalg.norm(s) + 1e-12
    u = np.cross(s, f)

    m = np.eye(4, dtype=np.float32)
    m[0, 0:3] = s
    m[1, 0:3] = u
    m[2, 0:3] = -f
    m[0, 3] = -float(np.dot(s, eye))
    m[1, 3] = -float(np.dot(u, eye))
    m[2, 3] = float(np.dot(f, eye))
    return m


def mat4_trs(tx, ty, tz, yaw_y=0.0, spin_x=0.0) -> np.ndarray:
    """Translate -> Rotate Y (steering) -> Rotate X (wheel spin)."""
    cy, sy = math.cos(yaw_y), math.sin(yaw_y)
    cx, sx = math.cos(spin_x), math.sin(spin_x)
    ry = np.array([
        [cy, 0, sy, 0],
        [0, 1, 0, 0],
        [-sy, 0, cy, 0],
        [0, 0, 0, 1],
    ], dtype=np.float32)
    rx = np.array([
        [1, 0, 0, 0],
        [0, cx, -sx, 0],
        [0, sx, cx, 0],
        [0, 0, 0, 1],
    ], dtype=np.float32)
    t = np.eye(4, dtype=np.float32)
    t[0, 3] = tx
    t[1, 3] = ty
    t[2, 3] = tz
    return t @ ry @ rx


# =============================================================================
# GLSL SHADERS
# =============================================================================

COMMON_CAM_GLSL = """
struct CamParams {
    vec3 pos;
    int model;     // 0 = pinhole, 1 = fisheye
    vec3 r_vec;
    float fx;
    vec3 d_vec;
    float fy;
    vec3 f_vec;
    float cx;
    float cy;
    float k1;
    float k2;
    float u_min;
    float u_max;
    float v_min;
    float v_max;
};

uniform vec3 u_cam_pos[4];
uniform vec3 u_cam_r[4];
uniform vec3 u_cam_d[4];
uniform vec3 u_cam_f[4];
uniform vec4 u_cam_intr[4];   // fx, fy, cx, cy
uniform vec4 u_cam_dist[4];   // model (0/1), k1, k2, max_angle_rad
uniform vec4 u_cam_roi[4];    // u_min, u_max, v_min, v_max
uniform vec3 u_cam_gain[4];   // live RGB exposure equalization

uniform sampler2D u_tex_cam0;
uniform sampler2D u_tex_cam1;
uniform sampler2D u_tex_cam2;
uniform sampler2D u_tex_cam3;

uniform sampler2D u_mask_cam0;
uniform sampler2D u_mask_cam1;
uniform sampler2D u_mask_cam2;
uniform sampler2D u_mask_cam3;

vec4 sample_camera_proj(int idx, vec3 world_p, out float out_mask, out float out_zc) {
    vec3 rel = world_p - u_cam_pos[idx];
    float xc = dot(rel, u_cam_r[idx]);
    float yc = dot(rel, u_cam_d[idx]);
    float zc = dot(rel, u_cam_f[idx]);
    out_zc = zc;
    out_mask = 0.0;

    float fx = u_cam_intr[idx].x;
    float fy = u_cam_intr[idx].y;
    float cx = u_cam_intr[idx].z;
    float cy = u_cam_intr[idx].w;
    float model = u_cam_dist[idx].x;
    float k1 = u_cam_dist[idx].y;
    float k2 = u_cam_dist[idx].z;
    float max_ang = u_cam_dist[idx].w;

    float u = -1.0;
    float v = -1.0;

    if (model > 0.5) {
        // Equidistant Kannala-Brandt fisheye
        float r_xy = sqrt(xc * xc + yc * yc);
        float theta = atan(r_xy, zc);
        if (zc < -0.15 || theta > max_ang) return vec4(0.0);
        float t2 = theta * theta;
        float td = theta * (1.0 + k1 * t2 + k2 * t2 * t2);
        float sc = (r_xy > 1e-6) ? (td / r_xy) : 1.0;
        u = (cx + fx * sc * xc) / 1280.0;
        v = (cy + fy * sc * yc) / 960.0;
    } else {
        // Pinhole with radial distortion
        if (zc < 0.15) return vec4(0.0);
        float xn = xc / zc;
        float yn = yc / zc;
        float r2 = xn * xn + yn * yn;
        if (r2 > 2.2) return vec4(0.0);
        float rad = 1.0 + k1 * r2 + k2 * r2 * r2;
        u = (cx + fx * xn * rad) / 1280.0;
        v = (cy + fy * yn * rad) / 960.0;
    }

    vec4 roi = u_cam_roi[idx];
    if (u < roi.x || u > roi.y || v < roi.z || v > roi.w) return vec4(0.0);

    vec2 uv = vec2(u, v);
    vec3 col = vec3(0.0);
    float m = 0.0;
    if (idx == 0) { col = texture(u_tex_cam0, uv).rgb; m = texture(u_mask_cam0, uv).r; }
    else if (idx == 1) { col = texture(u_tex_cam1, uv).rgb; m = texture(u_mask_cam1, uv).r; }
    else if (idx == 2) { col = texture(u_tex_cam2, uv).rgb; m = texture(u_mask_cam2, uv).r; }
    else { col = texture(u_tex_cam3, uv).rgb; m = texture(u_mask_cam3, uv).r; }

    // Soft border fade inside ROI for seam-free blending
    float edge_u = smoothstep(roi.x, roi.x + 0.055, u) * smoothstep(roi.y, roi.y - 0.055, u);
    float edge_v = smoothstep(roi.z, roi.z + 0.045, v) * smoothstep(roi.w, roi.w - 0.045, v);
    out_mask = m * edge_u * edge_v;
    col = clamp(col * u_cam_gain[idx], 0.0, 1.0);
    return vec4(col, out_mask);
}
"""

# Pass 1: GPU Ping-Pong Temporal Ground-Plane Memory Shader
BEV_MEM_VS = """
#version 330 core
in vec2 in_pos;
out vec2 v_uv;
void main() {
    v_uv = in_pos * 0.5 + 0.5;
    gl_Position = vec4(in_pos, 0.0, 1.0);
}
"""

BEV_MEM_FS = """
#version 330 core
in vec2 v_uv;
out vec4 fragColor;

uniform sampler2D u_prev_bev;
uniform float u_extent_m;
uniform float u_ds;
uniform float u_dpsi;
uniform float u_decay;
uniform int u_moving_rev;
""" + COMMON_CAM_GLSL + """
void main() {
    // Map v_uv in [0..1] to world ground (x, 0, z):
    // u=0 -> +E (left), u=1 -> -E (right); v=0 -> +E (front), v=1 -> -E (back)
    float x = u_extent_m * (1.0 - 2.0 * v_uv.x);
    float z = u_extent_m * (1.0 - 2.0 * v_uv.y);

    // 1. Backward ego-motion warp of previous BEV memory
    float c = cos(u_dpsi);
    float s = sin(u_dpsi);
    float dx_c = u_ds * sin(0.5 * u_dpsi);
    float dz_c = u_ds * cos(0.5 * u_dpsi);

    float x_old = c * x + s * z + dx_c;
    float z_old = -s * x + c * z + dz_c;

    vec2 prev_uv = vec2(0.5 * (1.0 - x_old / u_extent_m), 0.5 * (1.0 - z_old / u_extent_m));
    vec4 prev = vec4(0.0);
    if (prev_uv.x > 0.002 && prev_uv.x < 0.998 && prev_uv.y > 0.002 && prev_uv.y < 0.998) {
        prev = texture(u_prev_bev, prev_uv);
        prev.a *= u_decay;
    }

    vec3 col = prev.rgb;
    float conf = prev.a;

    // 2. Inject crisp ground observations from live cameras
    vec3 wp = vec3(x, 0.0, z);
    float m, zc;

    // Front camera: crisp road 3.1m .. 15.5m ahead -> feeds front blind zones & under-car chassis!
    vec4 c0 = sample_camera_proj(0, wp, m, zc);
    if (m > 0.01) {
        float rw = smoothstep(2.9, 3.8, z) * smoothstep(16.5, 11.5, z) * smoothstep(11.0, 6.5, abs(x));
        float w0 = m * rw;
        if (w0 > 0.005) {
            float alpha = (conf < 0.15) ? smoothstep(0.0, 0.25, w0) : clamp(w0 * 0.78, 0.0, 0.88);
            col = mix(col, c0.rgb, alpha);
            conf = max(conf, w0);
        }
    }

    // Back camera: crisp road -2.4m .. -12.5m behind
    vec4 c1 = sample_camera_proj(1, wp, m, zc);
    if (m > 0.01) {
        float rw = smoothstep(-2.2, -3.0, z) * smoothstep(-13.5, -8.5, z) * smoothstep(9.5, 5.5, abs(x));
        float w1 = m * rw * (u_moving_rev == 1 ? 0.95 : 0.65);
        if (w1 > 0.005) {
            float alpha = (conf < 0.15) ? smoothstep(0.0, 0.25, w1) : clamp(w1 * 0.65, 0.0, 0.80);
            col = mix(col, c1.rgb, alpha);
            conf = max(conf, w1);
        }
    }

    // Left & right repeaters: side ground strips close to car
    for (int ci = 2; ci <= 3; ci++) {
        vec4 cr = sample_camera_proj(ci, wp, m, zc);
        if (m > 0.01) {
            float side_d = length(vec2(x - u_cam_pos[ci].x, z - u_cam_pos[ci].z));
            float rw = smoothstep(11.5, 7.0, side_d) * smoothstep(1.2, -0.5, z);
            float wr = m * rw * 0.55;
            if (wr > 0.005) {
                float alpha = (conf < 0.15) ? smoothstep(0.0, 0.25, wr) : clamp(wr * 0.45, 0.0, 0.60);
                col = mix(col, cr.rgb, alpha);
                conf = max(conf, wr * 0.9);
            }
        }
    }

    fragColor = vec4(col, clamp(conf, 0.0, 1.0));
}
"""

# Pass 2: 3D Surround Bowl Shader
BOWL_VS = """
#version 330 core
in vec3 in_pos;
in float in_rho;
uniform mat4 u_mvp;
out vec3 v_world_pos;
out float v_rho;
void main() {
    v_world_pos = in_pos;
    v_rho = in_rho;
    gl_Position = u_mvp * vec4(in_pos, 1.0);
}
"""

BOWL_FS = """
#version 330 core
in vec3 v_world_pos;
in float v_rho;
out vec4 fragColor;

uniform sampler2D u_tex_bev_mem;
uniform float u_bev_extent_m;
uniform vec3 u_sky_top;
uniform vec3 u_sky_horizon;
uniform vec3 u_road_ambient;
uniform float u_car_shadow_alpha;
uniform float u_steer_angle_rad;   // front wheel angle (+ = left)
uniform float u_wheelbase;
uniform int u_gear;
uniform float u_time;
uniform int u_show_guides;
""" + COMMON_CAM_GLSL + """
void main() {
    vec3 wp = v_world_pos;
    float x = wp.x;
    float y = wp.y;
    float z = wp.z;

    // 1. Sample all 4 live cameras with smooth directional & distance weights
    vec3 live_sum = vec3(0.0);
    float live_wsum = 0.0;

    float az = atan(x, z); // 0 = front (+Z), +pi/2 = left (+X), +-pi = back (-Z)
    float abs_az = abs(az);
    float r_horiz = length(vec2(x, z));

    // Camera 0: FRONT
    {
        float m, zc;
        vec4 s = sample_camera_proj(0, wp, m, zc);
        if (m > 0.001 && z > 0.6) {
            float dir_w = smoothstep(0.68, 0.30, abs_az);
            float w = pow(m, 1.6) * (0.25 + 0.75 * dir_w) * 1.4;
            live_sum += s.rgb * w;
            live_wsum += w;
        }
    }

    // Camera 1: BACK
    {
        float m, zc;
        vec4 s = sample_camera_proj(1, wp, m, zc);
        if (m > 0.001 && z < -1.8) {
            // Back is sharpest right behind car; smooth feather toward sides (abs_az from 3.14 down to 1.85)
            float rear_align = smoothstep(1.75, 2.55, abs_az);
            // Boost right behind rear bumper where repeaters have steep angle
            float near_rear = smoothstep(-5.5, -2.5, z) * smoothstep(2.5, 0.8, abs(x));
            float w = pow(m, 1.5) * (0.18 + 0.82 * rear_align + 1.2 * near_rear);
            live_sum += s.rgb * w;
            live_wsum += w;
        }
    }

    // Camera 2: LEFT REPEATER
    {
        float m, zc;
        vec4 s = sample_camera_proj(2, wp, m, zc);
        if (m > 0.001 && x > -0.3) {
            // Strong on left flank (az in [1.1 .. 2.7]), taper gently behind rear centerline
            float side_w = smoothstep(-0.3, 1.2, x) * smoothstep(3.05, 2.35, abs_az);
            float w = pow(m, 1.6) * (0.12 + 0.95 * side_w);
            live_sum += s.rgb * w;
            live_wsum += w;
        }
    }

    // Camera 3: RIGHT REPEATER
    {
        float m, zc;
        vec4 s = sample_camera_proj(3, wp, m, zc);
        if (m > 0.001 && x < 0.3) {
            float side_w = smoothstep(0.3, -1.2, x) * smoothstep(3.05, 2.35, abs_az);
            float w = pow(m, 1.6) * (0.12 + 0.95 * side_w);
            live_sum += s.rgb * w;
            live_wsum += w;
        }
    }

    vec3 live_col = (live_wsum > 1e-4) ? (live_sum / live_wsum) : vec3(0.0);
    float live_alpha = smoothstep(0.0, 0.35, live_wsum);

    // 2. Sample Temporal BEV Ground Memory (fills under-car & front-left/front-right ground blind zones!)
    vec2 bev_uv = vec2(0.5 * (1.0 - x / u_bev_extent_m), 0.5 * (1.0 - z / u_bev_extent_m));
    vec4 bev = vec4(0.0);
    if (bev_uv.x > 0.01 && bev_uv.x < 0.99 && bev_uv.y > 0.01 && bev_uv.y < 0.99) {
        bev = texture(u_tex_bev_mem, bev_uv);
    }
    // Fade temporal memory gracefully as bowl rises above road level (y > 0.25m)
    float bev_height_fade = smoothstep(2.8, 0.15, y);
    float bev_edge_fade = smoothstep(0.01, 0.08, bev_uv.x) * smoothstep(0.99, 0.92, bev_uv.x)
                        * smoothstep(0.01, 0.08, bev_uv.y) * smoothstep(0.99, 0.92, bev_uv.y);
    float bev_alpha = bev.a * bev_height_fade * bev_edge_fade;

    // 3. Atmospheric matched fallback dome (road ambient -> horizon -> sky top) for non-camera upper-side wedges
    float h_t = clamp(y / 10.5, 0.0, 1.0);
    vec3 ambient_bg = mix(u_road_ambient, u_sky_horizon, smoothstep(0.0, 0.35, h_t));
    ambient_bg = mix(ambient_bg, u_sky_top, smoothstep(0.28, 0.92, h_t));

    // Subtle futuristic Tesla spatial radar grid in uncovered ambient zones ONLY
    float coverage = clamp(max(live_alpha, bev_alpha), 0.0, 1.0);
    if (coverage < 0.95) {
        float ring_pat = abs(fract(r_horiz * 0.25) - 0.5);
        float ring_line = smoothstep(0.025, 0.004, ring_pat) * 0.14;
        float spoke_pat = abs(fract((az / 3.14159265) * 8.0) - 0.5);
        float spoke_line = smoothstep(0.02, 0.004, spoke_pat) * 0.08;
        float grid_fade = smoothstep(24.0, 5.0, r_horiz) * smoothstep(6.0, 0.0, y);
        ambient_bg += vec3(0.22, 0.55, 0.85) * (ring_line + spoke_line) * grid_fade * (1.0 - coverage);
    }

    // Composite: ambient_bg -> temporal BEV memory -> crisp live 4-camera projection
    vec3 color = mix(ambient_bg, bev.rgb, smoothstep(0.0, 0.45, bev_alpha));
    color = mix(color, live_col, live_alpha);

    // 4. Subtle outer horizon atmospheric mist so rim blends smoothly into sky background
    float rim_mist = smoothstep(0.76, 1.0, (v_rho - 1.0) / 2.8);
    vec3 rim_col = mix(u_sky_horizon, u_sky_top, smoothstep(0.2, 0.95, h_t));
    color = mix(color, rim_col, rim_mist * 0.72);

    // 5. Automotive AVM Ground Overlays (only on flat road y < 0.08m)
    if (y < 0.08 && u_show_guides == 1) {
        // Subtle 1m / 2m / 3m proximity radar contour around car footprint
        vec2 car_d = max(abs(vec2(x, z)) - vec2(0.96, 2.40), vec2(0.0));
        float dist_car = length(car_d);
        float r1 = smoothstep(0.032, 0.008, abs(dist_car - 1.0)) * 0.22;
        float r2 = smoothstep(0.035, 0.008, abs(dist_car - 2.5)) * 0.14;
        // Soft subtle cyan-white spatial halo
        color = mix(color, vec3(0.45, 0.85, 1.0), r1 + r2);

        // Dynamic Ackermann Steering Trajectory Arcs (ahead in Drive, behind in Reverse!)
        float dir_sign = (u_gear == 2) ? -1.0 : 1.0;
        float z_rel = (z - dir_sign * 2.45) * dir_sign;
        if (z_rel > 0.15 && z_rel < 7.5) {
            // Curvature kappa = tan(delta) / L; positive delta -> turns LEFT (+X)
            float kappa = tan(u_steer_angle_rad) / u_wheelbase;
            // Lateral arc offset x_center(z_rel) ~ 0.5 * kappa * z_rel^2 (exact circle for larger steering)
            float x_center;
            if (abs(kappa) > 0.002) {
                float R = 1.0 / kappa;
                float arg = clamp(z_rel / abs(R), 0.0, 0.96);
                x_center = R * (1.0 - sqrt(max(0.001, 1.0 - arg * arg)));
            } else {
                x_center = 0.5 * kappa * z_rel * z_rel;
            }
            float half_track = 0.86;
            float d_left = abs((x - x_center) - half_track);
            float d_right = abs((x - x_center) + half_track);
            float track_line = max(smoothstep(0.065, 0.015, d_left), smoothstep(0.065, 0.015, d_right));
            float inside_corridor = smoothstep(half_track + 0.05, half_track - 0.12, abs(x - x_center));
            float len_fade = smoothstep(0.15, 0.85, z_rel) * smoothstep(7.5, 2.2, z_rel);

            // Distance tick crossbars at 2m, 4m, 6m
            float ticks = max(
                smoothstep(0.05, 0.015, abs(z_rel - 2.0)),
                smoothstep(0.05, 0.015, abs(z_rel - 4.5))
            ) * inside_corridor * 0.45;

            vec3 guide_col = (u_gear == 2) ? vec3(1.0, 0.72, 0.18) : vec3(0.22, 0.78, 1.0);
            float guide_a = (track_line * 0.52 + inside_corridor * 0.075 + ticks) * len_fade;
            color = mix(color, guide_col, clamp(guide_a, 0.0, 0.65));
        }

        // Soft Ambient-Occlusion Ground Contact Shadow beneath Tesla (fades out in Transparent Chassis mode!)
        vec2 sh_d = vec2(x / 1.12, z / 2.52);
        float sh_r = length(sh_d);
        float shadow = (1.0 - smoothstep(0.55, 1.18, sh_r)) * u_car_shadow_alpha;
        color *= (1.0 - 0.78 * shadow);
    }

    fragColor = vec4(color, 1.0);
}
"""

# Pass 3: 3D Tesla PBR Metallic Clearcoat / Glass / Emissive LED Shader
CAR_VS = """
#version 330 core
in vec3 in_pos;
in vec3 in_normal;
uniform mat4 u_model;
uniform mat4 u_vp;
out vec3 v_world_pos;
out vec3 v_normal;
void main() {
    vec4 wp = u_model * vec4(in_pos, 1.0);
    v_world_pos = wp.xyz;
    v_normal = normalize(mat3(u_model) * in_normal);
    gl_Position = u_vp * wp;
}
"""

CAR_FS = """
#version 330 core
in vec3 v_world_pos;
in vec3 v_normal;
out vec4 fragColor;

uniform vec3 u_eye_pos;
uniform vec3 u_base_color;
uniform float u_metallic;
uniform float u_roughness;
uniform float u_clearcoat;
uniform vec3 u_emissive;
uniform float u_opacity;
uniform float u_xray_mode;     // 0 = normal, 1 = transparent chassis Fresnel X-ray look
uniform vec3 u_sky_top;
uniform vec3 u_sky_horizon;
uniform vec3 u_road_ambient;

void main() {
    vec3 N = normalize(v_normal);
    if (!gl_FrontFacing) N = -N;
    vec3 V = normalize(u_eye_pos - v_world_pos);
    float NoV = max(dot(N, V), 0.001);

    // Key sun light + cool sky fill + soft rim back-light
    vec3 L_sun = normalize(vec3(0.45, 0.85, 0.35));
    vec3 L_fill = normalize(vec3(-0.6, 0.45, -0.5));
    float diff_sun = max(dot(N, L_sun), 0.0);
    float diff_fill = max(dot(N, L_fill), 0.0);

    // Hemisphere ambient lighting driven by actual scene sky & road!
    float hemi_t = clamp(N.y * 0.5 + 0.5, 0.0, 1.0);
    vec3 hemi_amb = mix(u_road_ambient * 0.75, mix(u_sky_horizon, u_sky_top, 0.5), hemi_t);

    // Procedural environment reflection along R = reflect(-V, N)
    vec3 R = reflect(-V, N);
    float ry = R.y;
    vec3 env_col;
    if (ry >= 0.0) {
        // Sky reflection with bright horizon studio band for sleek automotive sheen
        float hor_band = exp(-pow(ry * 4.5, 2.0)) * 0.35;
        env_col = mix(u_sky_horizon, u_sky_top, pow(ry, 0.65)) + vec3(hor_band);
    } else {
        env_col = mix(u_road_ambient * 0.85, u_road_ambient * 0.35, clamp(-ry * 2.2, 0.0, 1.0));
    }

    // Specular highlights (base + clearcoat lobe)
    vec3 H1 = normalize(L_sun + V);
    float shininess = mix(180.0, 14.0, u_roughness * u_roughness);
    float spec1 = pow(max(dot(N, H1), 0.0), shininess) * (1.2 - 0.7 * u_roughness);
    float spec_cc = pow(max(dot(N, H1), 0.0), 220.0) * u_clearcoat * 1.1;

    // Fresnel Schlick
    float F0 = mix(0.04, 0.65, u_metallic);
    float fresnel = F0 + (1.0 - F0) * pow(1.0 - NoV, 4.2);

    // Height-based subtle underside ambient occlusion
    float ao = smoothstep(0.08, 0.55, v_world_pos.y) * 0.35 + 0.65;

    vec3 diffuse = u_base_color * (hemi_amb * 0.72 + vec3(0.95, 0.94, 0.90) * diff_sun * 0.55 + vec3(0.75, 0.84, 0.95) * diff_fill * 0.22) * ao;
    vec3 spec_col = mix(vec3(1.0), u_base_color, u_metallic);
    vec3 refl_mix = mix(diffuse, env_col * mix(vec3(1.0), u_base_color, u_metallic * 0.6), fresnel * mix(0.85, 0.25, u_roughness));

    vec3 color = refl_mix + spec_col * (spec1 * 0.55 + spec_cc) + u_emissive;

    // Transparent Chassis X-Ray mode: subtle cyan-white Fresnel contour highlights!
    float final_alpha = u_opacity;
    if (u_xray_mode > 0.01) {
        float rim = pow(1.0 - NoV, 2.2);
        color = mix(color, mix(color, vec3(0.55, 0.90, 1.0), 0.45) + vec3(0.25, 0.65, 1.0) * rim * 0.85, u_xray_mode);
        final_alpha = mix(u_opacity, clamp(u_opacity + rim * 0.45, 0.12, 0.88), u_xray_mode);
    }

    // Mild filmic tone compression so highlights stay crisp
    color = color / (color + vec3(0.18)) * 1.18;
    fragColor = vec4(clamp(color, 0.0, 1.0), final_alpha);
}
"""


def create_bowl_mesh(a_flat=5.5, b_flat=7.5, rho_max=3.8, h_bowl=10.5, n_rad=72, n_ang=144):
    """
    Create an elliptical-flat + smooth parabolic-wall 3D surround bowl mesh.
    Returns (vertices [N, 4] as (x, y, z, rho), indices [M]).
    """
    # Denser rings near car and at flat->wall transition (rho = 1.0)
    r_inner = np.linspace(0.0, 1.0, 28, endpoint=False)
    r_outer = np.linspace(1.0, rho_max, n_rad - 28)
    rhos = np.concatenate([r_inner, r_outer])
    angs = np.linspace(0.0, 2.0 * math.pi, n_ang, endpoint=False)

    verts = np.zeros((len(rhos), n_ang, 4), dtype=np.float32)
    for i, rho in enumerate(rhos):
        if rho <= 1.0:
            y = 0.0
        else:
            t = (rho - 1.0) / (rho_max - 1.0)
            y = h_bowl * (t ** 2.2)
        for j, ang in enumerate(angs):
            x = rho * a_flat * math.sin(ang)
            z = rho * b_flat * math.cos(ang)
            verts[i, j] = (x, y, z, rho)

    nr = len(rhos)
    faces = []
    for i in range(nr - 1):
        for j in range(n_ang):
            jn = (j + 1) % n_ang
            a = i * n_ang + j
            b = (i + 1) * n_ang + j
            c = (i + 1) * n_ang + jn
            d = i * n_ang + jn
            faces.append((a, b, c))
            faces.append((a, c, d))

    return verts.reshape(-1, 4), np.array(faces, dtype=np.uint32).ravel()


class Tesla3DSurroundRenderer:
    """Native NVIDIA RTX ModernGL 3D Surround-View Renderer."""

    CAM_ORDER = ("front", "back", "left_repeater", "right_repeater")

    def __init__(self, calib: dict, width: int = 1920, height: int = 1080, bev_res: int = 768, bev_extent_m: float = 18.0, samples: int = 4):
        self.calib = calib
        self.width = width
        self.height = height
        self.bev_res = bev_res
        self.bev_extent_m = float(bev_extent_m)
        self.wheelbase = float(calib["vehicle"].get("wheelbase", 2.88))
        self.steer_ratio = float(calib["vehicle"].get("steering_ratio", 14.5))

        self.ctx = moderngl.create_standalone_context()
        self.ctx.enable(moderngl.DEPTH_TEST | moderngl.BLEND)
        self.ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA

        # MSAA main render target + resolve target
        self.fbo_msaa = self.ctx.framebuffer(
            color_attachments=[self.ctx.renderbuffer((width, height), components=4, samples=samples)],
            depth_attachment=self.ctx.depth_renderbuffer((width, height), samples=samples),
        )
        self.tex_resolve = self.ctx.texture((width, height), 4)
        self.fbo_resolve = self.ctx.framebuffer(color_attachments=[self.tex_resolve])

        # GPU Ping-Pong Temporal BEV FBOs (float16 precision for clean incremental blending!)
        self.bev_tex = [
            self.ctx.texture((bev_res, bev_res), 4, dtype="f2"),
            self.ctx.texture((bev_res, bev_res), 4, dtype="f2"),
        ]
        for t in self.bev_tex:
            t.filter = (moderngl.LINEAR, moderngl.LINEAR)
            t.repeat_x = False
            t.repeat_y = False
        self.bev_fbo = [
            self.ctx.framebuffer(color_attachments=[self.bev_tex[0]]),
            self.ctx.framebuffer(color_attachments=[self.bev_tex[1]]),
        ]
        self.bev_idx = 0

        # Compile shader programs
        self.prog_bev = self.ctx.program(vertex_shader=BEV_MEM_VS, fragment_shader=BEV_MEM_FS)
        self.prog_bowl = self.ctx.program(vertex_shader=BOWL_VS, fragment_shader=BOWL_FS)
        self.prog_car = self.ctx.program(vertex_shader=CAR_VS, fragment_shader=CAR_FS)

        # Fullscreen quad for BEV ping-pong pass
        quad = np.array([-1, -1, 1, -1, -1, 1, 1, 1], dtype=np.float32)
        self.vao_quad = self.ctx.simple_vertex_array(self.prog_bev, self.ctx.buffer(quad.tobytes()), "in_pos")

        # 3D Surround Bowl mesh
        bowl_v, bowl_i = create_bowl_mesh()
        self.vao_bowl = self.ctx.vertex_array(
            self.prog_bowl,
            [(self.ctx.buffer(bowl_v.tobytes()), "3f 1f", "in_pos", "in_rho")],
            self.ctx.buffer(bowl_i.tobytes()),
        )

        # 4 live camera RGB textures + 4 static feathered R8 mask textures
        self.cam_textures: Dict[str, moderngl.Texture] = {}
        self.mask_textures: Dict[str, moderngl.Texture] = {}
        for cam_name in self.CAM_ORDER:
            tex = self.ctx.texture((1280, 960), 3)
            tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
            tex.repeat_x = False
            tex.repeat_y = False
            self.cam_textures[cam_name] = tex

            mask_f = build_cam_mask(calib["cameras"][cam_name], 1280, 960, feather_px=42.0)
            mask_u8 = np.clip(mask_f * 255.0, 0, 255).astype(np.uint8)
            mtex = self.ctx.texture((1280, 960), 1, data=mask_u8.tobytes())
            mtex.filter = (moderngl.LINEAR, moderngl.LINEAR)
            mtex.repeat_x = False
            mtex.repeat_y = False
            self.mask_textures[cam_name] = mtex

        # Upload camera calibration uniforms to both BEV and Bowl shaders
        self._upload_camera_uniforms(self.prog_bev)
        self._upload_camera_uniforms(self.prog_bowl)

        # Build & upload 3D Tesla model meshes
        self.tesla_model = build_tesla_model()
        self.car_vaos: Dict[str, moderngl.VertexArray] = {}
        for part_name, (v, n, f) in self.tesla_model["static_parts"].items():
            self.car_vaos[part_name] = self._make_car_vao(v, n, f)

        self.wheel_vaos = {"left": {}, "right": {}}
        for side in ("left", "right"):
            for sub_name, (v, n, f) in self.tesla_model["wheel_meshes"][side].items():
                self.wheel_vaos[side][sub_name] = self._make_car_vao(v, n, f)

        # Dynamic state
        self.wheel_spin_rad = 0.0
        self.cam_gains = {c: np.ones(3, dtype=np.float32) for c in self.CAM_ORDER}
        self.sky_top = np.array([0.28, 0.44, 0.68], dtype=np.float32)
        self.sky_horizon = np.array([0.62, 0.70, 0.78], dtype=np.float32)
        self.road_ambient = np.array([0.32, 0.33, 0.34], dtype=np.float32)

        self.reset_memory()

    def _make_car_vao(self, verts: np.ndarray, norms: np.ndarray, faces: np.ndarray):
        inter = np.hstack([verts.astype(np.float32), norms.astype(np.float32)])
        vbo = self.ctx.buffer(inter.tobytes())
        ibo = self.ctx.buffer(faces.astype(np.uint32).ravel().tobytes())
        return self.ctx.vertex_array(self.prog_car, [(vbo, "3f 3f", "in_pos", "in_normal")], ibo)

    def _upload_camera_uniforms(self, prog):
        pos_list, r_list, d_list, f_list = [], [], [], []
        intr_list, dist_list, roi_list = [], [], []
        for cam_name in self.CAM_ORDER:
            c = self.calib["cameras"][cam_name]
            rv, dv, fv = camera_basis(c["yaw_deg"], c["pitch_deg"], c["roll_deg"])
            pos_list.append(tuple(float(x) for x in c["pos"]))
            r_list.append(tuple(float(x) for x in rv))
            d_list.append(tuple(float(x) for x in dv))
            f_list.append(tuple(float(x) for x in fv))
            intr_list.append((float(c["fx"]), float(c["fy"]), float(c["cx"]), float(c["cy"])))
            is_fish = 1.0 if c["model"] == "fisheye" else 0.0
            dist_list.append((is_fish, float(c.get("k1", 0.0)), float(c.get("k2", 0.0)), math.radians(86.0)))
            roi_list.append((float(c.get("u_min", 0.0)), float(c.get("u_max", 1.0)), float(c.get("v_min", 0.0)), float(c.get("v_max", 1.0))))

        prog["u_cam_pos"].value = pos_list
        prog["u_cam_r"].value = r_list
        prog["u_cam_d"].value = d_list
        prog["u_cam_f"].value = f_list
        prog["u_cam_intr"].value = intr_list
        prog["u_cam_dist"].value = dist_list
        prog["u_cam_roi"].value = roi_list

        for idx in range(4):
            prog[f"u_tex_cam{idx}"].value = idx
            prog[f"u_mask_cam{idx}"].value = 4 + idx

    def reset_memory(self):
        for fbo in self.bev_fbo:
            fbo.use()
            self.ctx.clear(0.0, 0.0, 0.0, 0.0)
        self.bev_idx = 0
        self.wheel_spin_rad = 0.0
        self.cam_gains = {c: np.ones(3, dtype=np.float32) for c in self.CAM_ORDER}

    def _estimate_scene_lighting_and_gains(self, frames_rgb: Dict[str, np.ndarray]):
        """Fast lightweight sampling of road luminance, inter-camera exposure gain, and sky gradient."""
        # Sample lower-center road patch from each camera for fast gain matching (~0.1ms)
        road_means = {}
        patches = {
            "front": (slice(620, 860, 8), slice(420, 860, 8)),
            "back": (slice(360, 620, 8), slice(380, 900, 8)),
            "left_repeater": (slice(680, 900, 8), slice(300, 950, 8)),
            "right_repeater": (slice(680, 900, 8), slice(330, 980, 8)),
        }
        for c, (ys, xs) in patches.items():
            road_means[c] = frames_rgb[c][ys, xs].mean(axis=(0, 1)).astype(np.float32) / 255.0

        avg_road = np.mean(list(road_means.values()), axis=0)
        ref = 0.55 * road_means["front"] + 0.45 * avg_road

        for c, m in road_means.items():
            raw = np.clip(ref / np.maximum(m, 0.06), 0.78, 1.32)
            luma = float(np.mean(raw))
            target = 0.55 * luma + 0.45 * raw
            self.cam_gains[c] = 0.92 * self.cam_gains[c] + 0.08 * target

        # Estimate sky top & horizon color from upper front + repeater bands
        sky_t = frames_rgb["front"][20:140:6, 200:1080:12].mean(axis=(0, 1)).astype(np.float32) / 255.0
        sky_h = frames_rgb["front"][220:360:6, 200:1080:12].mean(axis=(0, 1)).astype(np.float32) / 255.0
        self.sky_top = 0.92 * self.sky_top + 0.08 * sky_t
        self.sky_horizon = 0.92 * self.sky_horizon + 0.08 * sky_h
        self.road_ambient = 0.92 * self.road_ambient + 0.08 * np.clip(ref, 0.12, 0.75)

    def update_frame(self, frames_bgr: Dict[str, np.ndarray], tel: TelemetryFrame, dt: float):
        """Upload 4 synchronized frames and advance GPU Temporal BEV Memory."""
        frames_rgb = {}
        for idx, cam_name in enumerate(self.CAM_ORDER):
            rgb = cv2.cvtColor(frames_bgr[cam_name], cv2.COLOR_BGR2RGB)
            frames_rgb[cam_name] = rgb
            self.cam_textures[cam_name].write(rgb.tobytes())
            self.cam_textures[cam_name].use(location=idx)
            self.mask_textures[cam_name].use(location=4 + idx)

        self._estimate_scene_lighting_and_gains(frames_rgb)
        gain_tuples = [tuple(float(x) for x in self.cam_gains[c]) for c in self.CAM_ORDER]

        # Ego-motion kinematics
        v = float(tel.speed_mps)
        if tel.gear == 2 and v > 0:
            v = -v
        ds = v * dt
        delta_rad = -math.radians(float(tel.steering_deg) / self.steer_ratio)
        dpsi = ds * math.tan(delta_rad) / self.wheelbase
        self.wheel_spin_rad += ds / 0.345

        # Pass 1: GPU Ping-Pong BEV Memory Update
        src_idx = self.bev_idx
        dst_idx = 1 - self.bev_idx
        self.bev_fbo[dst_idx].use()
        self.ctx.viewport = (0, 0, self.bev_res, self.bev_res)
        self.ctx.disable(moderngl.DEPTH_TEST)
        self.ctx.disable(moderngl.BLEND)

        self.bev_tex[src_idx].use(location=8)
        self.prog_bev["u_prev_bev"].value = 8
        self.prog_bev["u_extent_m"].value = self.bev_extent_m
        self.prog_bev["u_ds"].value = float(ds)
        self.prog_bev["u_dpsi"].value = float(dpsi)
        self.prog_bev["u_decay"].value = float(math.exp(-abs(ds) / 30.0))
        self.prog_bev["u_moving_rev"].value = 1 if (tel.gear == 2 or v < -0.2) else 0
        self.prog_bev["u_cam_gain"].value = gain_tuples

        self.vao_quad.render(moderngl.TRIANGLE_STRIP)
        self.bev_idx = dst_idx

    def render_view(
        self,
        eye_pos: Tuple[float, float, float],
        target_pos: Tuple[float, float, float],
        tel: TelemetryFrame,
        time_sec: float,
        fov_y_deg: float = 48.0,
        car_opacity: float = 1.0,
        xray_mode: float = 0.0,
        show_guides: bool = True,
    ) -> np.ndarray:
        """Render one 3D Surround-View frame and return (H, W, 3) uint8 BGR numpy array."""
        self.fbo_msaa.use()
        self.ctx.viewport = (0, 0, self.width, self.height)
        self.ctx.enable(moderngl.DEPTH_TEST)
        self.ctx.enable(moderngl.BLEND)
        self.ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA

        # Clear to live sky top color
        self.ctx.clear(float(self.sky_top[0]), float(self.sky_top[1]), float(self.sky_top[2]), 1.0)

        proj = mat4_perspective(fov_y_deg, self.width / float(self.height), 0.15, 160.0)
        view = mat4_look_at(eye_pos, target_pos)
        vp = proj @ view
        vp_bytes = vp.T.astype(np.float32).tobytes()

        # Bind 4 live camera textures + 4 masks + current BEV memory
        for idx, cam_name in enumerate(self.CAM_ORDER):
            self.cam_textures[cam_name].use(location=idx)
            self.mask_textures[cam_name].use(location=4 + idx)
        self.bev_tex[self.bev_idx].use(location=8)

        gain_tuples = [tuple(float(x) for x in self.cam_gains[c]) for c in self.CAM_ORDER]
        delta_rad = -math.radians(float(tel.steering_deg) / self.steer_ratio)

        # ---- DRAW 3D SURROUND BOWL ----
        self.prog_bowl["u_mvp"].write(vp_bytes)
        self.prog_bowl["u_tex_bev_mem"].value = 8
        self.prog_bowl["u_bev_extent_m"].value = self.bev_extent_m
        self.prog_bowl["u_cam_gain"].value = gain_tuples
        self.prog_bowl["u_sky_top"].value = tuple(float(x) for x in self.sky_top)
        self.prog_bowl["u_sky_horizon"].value = tuple(float(x) for x in self.sky_horizon)
        self.prog_bowl["u_road_ambient"].value = tuple(float(x) for x in self.road_ambient)
        self.prog_bowl["u_car_shadow_alpha"].value = float(car_opacity * (1.0 - 0.85 * xray_mode))
        self.prog_bowl["u_steer_angle_rad"].value = float(delta_rad)
        self.prog_bowl["u_wheelbase"].value = self.wheelbase
        self.prog_bowl["u_gear"].value = int(tel.gear)
        self.prog_bowl["u_time"].value = float(time_sec)
        self.prog_bowl["u_show_guides"].value = 1 if show_guides else 0

        self.vao_bowl.render(moderngl.TRIANGLES)

        # ---- DRAW 3D PBR TESLA VEHICLE ----
        self.prog_car["u_vp"].write(vp_bytes)
        self.prog_car["u_eye_pos"].value = tuple(float(x) for x in eye_pos)
        self.prog_car["u_sky_top"].value = tuple(float(x) for x in self.sky_top)
        self.prog_car["u_sky_horizon"].value = tuple(float(x) for x in self.sky_horizon)
        self.prog_car["u_road_ambient"].value = tuple(float(x) for x in self.road_ambient)

        # Blinker pulse (1.65 Hz crisp LED square-smooth wave)
        blink_wave = 1.0 if (math.sin(time_sec * 2.0 * math.pi * 1.65) > -0.1) else 0.0
        bl_on = 1.0 if (tel.blinker_left and blink_wave > 0.5) else 0.0
        br_on = 1.0 if (tel.blinker_right and blink_wave > 0.5) else 0.0
        brake_on = 1.0 if tel.brake_applied else 0.0

        identity_bytes = np.eye(4, dtype=np.float32).T.tobytes()

        # Material presets: (base_rgb, metallic, roughness, clearcoat, emissive_rgb, opacity_scale)
        part_materials = {
            "trim":       ((0.06, 0.065, 0.075), 0.15, 0.42, 0.25, (0.0, 0.0, 0.0), 1.0),
            "plate":      ((0.20, 0.72, 0.36),   0.10, 0.35, 0.40, (0.04, 0.10, 0.05), 1.0),
            "body":       ((0.91, 0.925, 0.945), 0.25, 0.18, 1.00, (0.0, 0.0, 0.0), 1.0),
            "glass":      ((0.05, 0.07, 0.10),   0.10, 0.06, 1.00, (0.0, 0.0, 0.0), 0.92),
            "headlights": ((0.95, 0.97, 1.00),   0.10, 0.10, 0.90, (1.35, 1.45, 1.65), 1.0),
            "taillights": (
                (0.55, 0.03, 0.03), 0.10, 0.12, 0.85,
                (1.90, 0.12, 0.06) if brake_on > 0.5 else (0.55, 0.03, 0.02),
                1.0,
            ),
            "blinker_l":  (
                (0.95, 0.55, 0.05) if bl_on > 0.5 else (0.28, 0.18, 0.06), 0.10, 0.15, 0.70,
                (2.2, 1.15, 0.05) if bl_on > 0.5 else (0.0, 0.0, 0.0),
                1.0,
            ),
            "blinker_r":  (
                (0.95, 0.55, 0.05) if br_on > 0.5 else (0.28, 0.18, 0.06), 0.10, 0.15, 0.70,
                (2.2, 1.15, 0.05) if br_on > 0.5 else (0.0, 0.0, 0.0),
                1.0,
            ),
        }

        # Draw wheels first (with live spin & front-wheel steering!)
        wheel_mats = {
            "tire":    ((0.07, 0.075, 0.08), 0.0, 0.85, 0.0, (0.0, 0.0, 0.0)),
            "rim":     ((0.24, 0.26, 0.30),  0.80, 0.25, 0.65, (0.0, 0.0, 0.0)),
            "caliper": ((0.78, 0.10, 0.10),  0.35, 0.30, 0.70, (0.05, 0.0, 0.0)),
        }
        self.prog_car["u_xray_mode"].value = float(xray_mode * 0.55)
        for w_name, (wx, wy, wz, side_sign, is_front) in self.tesla_model["wheel_positions"].items():
            side_key = "left" if side_sign > 0 else "right"
            steer_y = delta_rad if is_front else 0.0
            m_wheel = mat4_trs(wx, wy, wz, yaw_y=steer_y, spin_x=self.wheel_spin_rad)
            self.prog_car["u_model"].write(m_wheel.T.astype(np.float32).tobytes())
            for sub_name, (col, met, rough, cc, em) in wheel_mats.items():
                self.prog_car["u_base_color"].value = col
                self.prog_car["u_metallic"].value = met
                self.prog_car["u_roughness"].value = rough
                self.prog_car["u_clearcoat"].value = cc
                self.prog_car["u_emissive"].value = em
                self.prog_car["u_opacity"].value = float(max(car_opacity, 0.45))
                self.wheel_vaos[side_key][sub_name].render(moderngl.TRIANGLES)

        # Draw static car body & details
        # In transparent chassis mode, disable depth-write for semi-transparent shell so inner structure & road stay crisp
        if car_opacity < 0.95:
            self.ctx.depth_mask = False
        self.prog_car["u_model"].write(identity_bytes)
        self.prog_car["u_xray_mode"].value = float(xray_mode)

        draw_order = ("trim", "plate", "body", "glass", "headlights", "taillights", "blinker_l", "blinker_r")
        for part_name in draw_order:
            col, met, rough, cc, em, op_s = part_materials[part_name]
            self.prog_car["u_base_color"].value = col
            self.prog_car["u_metallic"].value = met
            self.prog_car["u_roughness"].value = rough
            self.prog_car["u_clearcoat"].value = cc
            self.prog_car["u_emissive"].value = em
            is_light = part_name in ("headlights", "taillights", "blinker_l", "blinker_r")
            self.prog_car["u_opacity"].value = 1.0 if is_light else float(car_opacity * op_s)
            self.car_vaos[part_name].render(moderngl.TRIANGLES)

        self.ctx.depth_mask = True

        # Resolve MSAA -> texture -> numpy BGR frame (flip vertical for OpenCV/FFmpeg top-down)
        self.ctx.copy_framebuffer(self.fbo_resolve, self.fbo_msaa)
        raw = self.fbo_resolve.read(components=3, alignment=1)
        img_rgb = np.frombuffer(raw, dtype=np.uint8).reshape((self.height, self.width, 3))
        img_bgr = cv2.cvtColor(np.flipud(img_rgb), cv2.COLOR_RGB2BGR)
        return img_bgr

    def release(self):
        self.ctx.release()
