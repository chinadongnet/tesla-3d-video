"""
Tesla FSD 15 Style 3D World Map Renderer (Native NVIDIA RTX ModernGL, 4x/8x MSAA).

Renders a serene, architectural, full-screen Tesla FSD v14/v15 style 3D driving world
directly from the reconstructed multi-camera World Scene (`fsd_perception.py`):
  - Endless matte alabaster (Light Mode) or obsidian-slate (Dark Mode) world plane with
    soft horizon atmospheric fog and subtle architectural map grid
  - Continuous 3D extruded road ribbon, bevelled raised sidewalks, painted white/yellow
    solid & dashed lane markings, and 3D crosswalk zebra stripes
  - Luminous Tesla FSD Blue Predicted Path Ribbon curving ahead along the real future
    driving trajectory with animated flowing pulse & turn-signal edge accent
  - Detailed 19,720-tri Pearl White Ego Tesla Model 3/Y with live SEI spinning wheels,
    steering front wheels, glowing brake lights, pulsing amber blinkers, and contact shadow
  - Smoothly tracked 3D traffic vehicles (sedan, suv, truck, bus, e-bike/rider, pedestrian,
    orange cone, R/Y/G traffic lights) with ground contact shadows, lead-vehicle highlight,
    and real-time brake-light glow
  - Minimalist Apple-Maps / Tesla-FSD 3D roadside architectural buildings, street trees,
    and slender street lamps anchored permanently in Global World Coordinates
"""

import math
from typing import Dict, List, Optional, Tuple
import cv2
import moderngl
import numpy as np

from fsd_assets import build_all_fsd_assets
from renderer_gl import mat4_look_at, mat4_perspective
from tesla_model import build_tesla_model


# =============================================================================
# MATRIX HELPERS
# =============================================================================

def mat4_pos_yaw_scale(tx: float, ty: float, tz: float, yaw_y: float = 0.0, sx: float = 1.0, sy: float = 1.0, sz: float = 1.0) -> np.ndarray:
    cy, sy_ = math.cos(yaw_y), math.sin(yaw_y)
    return np.array([
        [cy * sx,  0.0, sy_ * sz, tx],
        [0.0,      sy,  0.0,      ty],
        [-sy_ * sx, 0.0, cy * sz, tz],
        [0.0,      0.0, 0.0,      1.0],
    ], dtype=np.float32)


def mat4_wheel_in_world(ex: float, ez: float, psi: float, lx: float, ly: float, lz: float, steer_y: float, spin_x: float) -> np.ndarray:
    m_ego = mat4_pos_yaw_scale(ex, 0.0, ez, psi)
    cy, sy = math.cos(steer_y), math.sin(steer_y)
    cx, sx = math.cos(spin_x), math.sin(spin_x)
    m_loc = np.array([
        [cy, 0, sy, lx],
        [0,  1, 0,  ly],
        [-sy, 0, cy, lz],
        [0,  0, 0,  1],
    ], dtype=np.float32) @ np.array([
        [1, 0,  0,  0],
        [0, cx, -sx, 0],
        [0, sx, cx,  0],
        [0, 0,  0,  1],
    ], dtype=np.float32)
    return m_ego @ m_loc


# =============================================================================
# GLSL SHADERS FOR TESLA FSD 15 WORLD VISUALIZATION
# =============================================================================

# 1. Architectural Endless Ground Plane (with subtle map grid + smooth horizon fog)
GROUND_VS = """
#version 330 core
in vec3 in_pos;
uniform mat4 u_vp;
uniform vec2 u_center_xz;
out vec3 v_wp;
void main() {
    vec3 wp = vec3(in_pos.x + u_center_xz.x, in_pos.y, in_pos.z + u_center_xz.y);
    v_wp = wp;
    gl_Position = u_vp * vec4(wp, 1.0);
}
"""

GROUND_FS = """
#version 330 core
in vec3 v_wp;
out vec4 fragColor;
uniform vec3 u_ego_pos;
uniform vec3 u_ground_col;
uniform vec3 u_grid_col;
uniform vec3 u_fog_col;
uniform float u_fog_start;
uniform float u_fog_end;

void main() {
    float dist = length(v_wp.xz - u_ego_pos.xz);
    // Subtle architectural 10m world-map grid lines
    vec2 g = abs(fract(v_wp.xz / 10.0 - 0.5) - 0.5) / max(fwidth(v_wp.xz / 10.0), vec2(1e-4));
    float line = 1.0 - min(min(g.x, g.y), 1.0);
    float grid_fade = smoothstep(55.0, 12.0, dist);
    vec3 col = mix(u_ground_col, u_grid_col, line * 0.22 * grid_fade);

    // Smooth atmospheric horizon fog
    float fog = smoothstep(u_fog_start, u_fog_end, dist);
    col = mix(col, u_fog_col, fog);
    fragColor = vec4(col, 1.0);
}
"""

# 2. World-Space Flat & Extruded Road / Sidewalk / Lane / Crosswalk Geometry Shader
WORLD_MESH_VS = """
#version 330 core
in vec3 in_pos;
in vec3 in_normal;
in vec3 in_color;
uniform mat4 u_vp;
out vec3 v_wp;
out vec3 v_n;
out vec3 v_col;
void main() {
    v_wp = in_pos;
    v_n = in_normal;
    v_col = in_color;
    gl_Position = u_vp * vec4(in_pos, 1.0);
}
"""

WORLD_MESH_FS = """
#version 330 core
in vec3 v_wp;
in vec3 v_n;
in vec3 v_col;
out vec4 fragColor;
uniform vec3 u_ego_pos;
uniform vec3 u_fog_col;
uniform float u_fog_start;
uniform float u_fog_end;
uniform float u_is_dark;

void main() {
    vec3 N = normalize(v_n);
    vec3 L = normalize(vec3(0.38, 0.88, 0.28));
    float ndl = max(dot(N, L), 0.0);
    float amb = mix(0.76, 0.62, u_is_dark);
    float diff = mix(0.28, 0.42, u_is_dark) * ndl;
    vec3 col = v_col * (amb + diff);

    float dist = length(v_wp.xz - u_ego_pos.xz);
    float fog = smoothstep(u_fog_start, u_fog_end, dist);
    col = mix(col, u_fog_col, fog);
    fragColor = vec4(col, 1.0);
}
"""

# 3. Studio-Lit PBR Object Shader (Ego Tesla, Traffic Cars, Riders, Pedestrians, Trees, Architectural Buildings)
OBJ_VS = """
#version 330 core
in vec3 in_pos;
in vec3 in_normal;
uniform mat4 u_model;
uniform mat4 u_vp;
out vec3 v_wp;
out vec3 v_n;
out float v_local_y;
void main() {
    vec4 wp = u_model * vec4(in_pos, 1.0);
    v_wp = wp.xyz;
    v_n = normalize(mat3(u_model) * in_normal);
    v_local_y = wp.y;
    gl_Position = u_vp * wp;
}
"""

OBJ_FS = """
#version 330 core
in vec3 v_wp;
in vec3 v_n;
in float v_local_y;
out vec4 fragColor;

uniform vec3 u_eye_pos;
uniform vec3 u_ego_pos;
uniform vec3 u_base_color;
uniform float u_metallic;
uniform float u_roughness;
uniform float u_clearcoat;
uniform vec3 u_emissive;
uniform float u_opacity;
uniform float u_is_building;
uniform float u_is_dark;
uniform vec3 u_fog_col;
uniform float u_fog_start;
uniform float u_fog_end;

void main() {
    vec3 N = normalize(v_n);
    if (!gl_FrontFacing) N = -N;
    vec3 V = normalize(u_eye_pos - v_wp);
    float NoV = max(dot(N, V), 0.001);

    // Clean Tesla Studio Three-Point Lighting (overhead soft sun + cool sky fill + crisp rim)
    vec3 L_key  = normalize(vec3(0.45, 0.82, 0.35));
    vec3 L_fill = normalize(vec3(-0.60, 0.48, -0.55));
    float d_key = max(dot(N, L_key), 0.0);
    float d_fill = max(dot(N, L_fill), 0.0);

    vec3 sky_col = mix(vec3(0.95, 0.97, 1.0), vec3(0.14, 0.20, 0.30), u_is_dark);
    vec3 grd_col = mix(vec3(0.70, 0.73, 0.78), vec3(0.06, 0.08, 0.11), u_is_dark);
    vec3 hemi = mix(grd_col, sky_col, clamp(N.y * 0.5 + 0.5, 0.0, 1.0));

    // Studio environment reflection
    vec3 R = reflect(-V, N);
    float ry = R.y;
    vec3 env_col = (ry >= 0.0)
        ? mix(sky_col, mix(vec3(1.0), vec3(0.35, 0.50, 0.72), u_is_dark), exp(-pow(ry * 3.8, 2.0)) * 0.45)
        : mix(grd_col, grd_col * 0.55, clamp(-ry * 2.0, 0.0, 1.0));

    vec3 H = normalize(L_key + V);
    float shin = mix(160.0, 12.0, u_roughness * u_roughness);
    float spec = pow(max(dot(N, H), 0.0), shin) * (1.0 - 0.65 * u_roughness);
    float spec_cc = pow(max(dot(N, H), 0.0), 220.0) * u_clearcoat;

    float F0 = mix(0.04, 0.65, u_metallic);
    float fresnel = F0 + (1.0 - F0) * pow(1.0 - NoV, 4.0);

    vec3 base = u_base_color;
    // Subtle architectural floor bands + base AO + dark-mode rim glow on 3D World Map buildings!
    if (u_is_building > 0.5) {
        float floor_band = smoothstep(0.08, 0.14, fract(v_local_y / 3.4));
        float side_mask = 1.0 - abs(N.y);
        float band_tint = mix(mix(0.935, 1.0, floor_band), mix(0.84, 1.12, floor_band), u_is_dark);
        base *= mix(1.0, band_tint, side_mask);
        // Subtle darker base AO near sidewalk
        float b_ao = smoothstep(0.0, 2.8, v_local_y) * 0.16 + 0.84;
        base *= b_ao;
    }

    float height_ao = (u_is_building > 0.5) ? 1.0 : (smoothstep(0.04, 0.45, v_local_y) * 0.25 + 0.75);
    vec3 diff_col = base * (hemi * mix(0.68, 0.62, u_is_dark) + vec3(1.0, 0.99, 0.97) * d_key * 0.44 + vec3(0.78, 0.86, 0.98) * d_fill * 0.18) * height_ao;
    vec3 refl_col = mix(diff_col, env_col * mix(vec3(1.0), base, u_metallic * 0.5), fresnel * mix(0.80, 0.18, u_roughness));

    vec3 col = refl_col + vec3(spec * 0.42 + spec_cc * 0.85) + u_emissive;
    if (u_is_building > 0.5 && u_is_dark > 0.5) {
        // Subtle crisp architectural cyan-slate edge contour in Night FSD mode
        col += vec3(0.14, 0.24, 0.40) * pow(1.0 - NoV, 2.6) * 0.55;
    }

    // Smooth atmospheric fog
    float dist = length(v_wp.xz - u_ego_pos.xz);
    float fog = smoothstep(u_fog_start, u_fog_end, dist);
    col = mix(col, u_fog_col, fog);

    // Subtle proximity fade if camera gets very close to a roadside building
    float alpha = u_opacity;
    if (u_is_building > 0.5) {
        float cam_d = length(u_eye_pos - v_wp);
        alpha *= smoothstep(3.5, 9.5, cam_d);
        alpha *= (1.0 - fog * 0.65);
    }

    fragColor = vec4(clamp(col, 0.0, 1.0), alpha);
}
"""

# 4. Soft Radial Ambient-Occlusion Contact Shadow Quad (under every car, pedestrian, tree!)
SHADOW_VS = """
#version 330 core
in vec2 in_quad;
uniform mat4 u_model;
uniform mat4 u_vp;
out vec2 v_uv;
void main() {
    v_uv = in_quad;
    vec4 wp = u_model * vec4(in_quad.x, 0.012, in_quad.y, 1.0);
    gl_Position = u_vp * wp;
}
"""

SHADOW_FS = """
#version 330 core
in vec2 v_uv;
out vec4 fragColor;
uniform vec3 u_color;
uniform float u_strength;
uniform float u_ring_mode;   // 0 = soft shadow blob, 1 = glowing Tesla lead/ego target ring
void main() {
    float r = length(v_uv);
    if (r > 1.0) discard;
    if (u_ring_mode > 0.5) {
        float ring = smoothstep(0.10, 0.02, abs(r - 0.86));
        float inner = smoothstep(0.86, 0.40, r) * 0.14;
        fragColor = vec4(u_color, (ring * 0.65 + inner) * u_strength);
    } else {
        // Rounded-box / elliptical contact shadow
        float a = pow(1.0 - smoothstep(0.30, 1.0, r), 1.7) * u_strength;
        fragColor = vec4(u_color, a);
    }
}
"""

# 5. Iconic Tesla FSD 15 Luminous Blue Predicted Driving Path Ribbon Shader
RIBBON_VS = """
#version 330 core
in vec3 in_pos;
in vec2 in_uv;   // x: -1..+1 across width, y: 0..1 along path length (0=car nose, 1=far ahead)
uniform mat4 u_vp;
out vec2 v_uv;
void main() {
    v_uv = in_uv;
    gl_Position = u_vp * vec4(in_pos, 1.0);
}
"""

RIBBON_FS = """
#version 330 core
in vec2 v_uv;
out vec4 fragColor;
uniform float u_time;
uniform float u_speed;
uniform float u_blinker_l;
uniform float u_blinker_r;
uniform float u_is_dark;

void main() {
    float u = v_uv.x;  // -1 (right) .. +1 (left)
    float v = v_uv.y;  // 0 (near car) .. 1 (far)
    float au = abs(u);

    // Core Tesla Blue gradient (#1986FF -> #57C4FF)
    vec3 col_near = mix(vec3(0.08, 0.50, 0.98), vec3(0.12, 0.62, 1.00), u_is_dark);
    vec3 col_far  = mix(vec3(0.32, 0.74, 1.00), vec3(0.38, 0.86, 1.00), u_is_dark);
    vec3 col = mix(col_near, col_far, v);

    // Crisp luminous center filament + smooth glowing Gaussian body + soft bright edge rails
    float body = smoothstep(1.0, 0.52, au);
    float edge_rail = smoothstep(0.14, 0.02, abs(au - 0.80)) * 0.55;
    float center_line = smoothstep(0.12, 0.0, au) * 0.35;

    // Animated forward-flowing chevrons/energy waves proportional to vehicle speed!
    float phase = v * 9.0 - u_time * (1.2 + u_speed * 0.25) - au * 0.55;
    float chevron = pow(max(0.0, sin(phase * 6.28318) * 0.5 + 0.5), 5.0) * 0.26 * (1.0 - au * 0.7);

    // Turn-signal edge highlight if left/right blinker is active
    float blink_pulse = smoothstep(-0.1, 0.2, sin(u_time * 2.0 * 3.14159 * 1.65));
    if (u_blinker_l > 0.5 && u > 0.35) {
        col = mix(col, vec3(0.18, 0.92, 0.58), smoothstep(0.35, 0.85, u) * blink_pulse * 0.75);
    }
    if (u_blinker_r > 0.5 && u < -0.35) {
        col = mix(col, vec3(0.18, 0.92, 0.58), smoothstep(0.35, 0.85, -u) * blink_pulse * 0.75);
    }

    // Fade in smoothly in front of bumper and fade out gracefully into horizon
    float len_fade = smoothstep(0.0, 0.08, v) * smoothstep(1.0, 0.28, v);
    float alpha = (body * 0.46 + edge_rail + center_line + chevron) * len_fade;
    col += vec3(0.20, 0.32, 0.45) * (center_line + chevron);

    fragColor = vec4(clamp(col, 0.0, 1.0), clamp(alpha, 0.0, 0.88));
}
"""


# =============================================================================
# ROAD & LANE WORLD GEOMETRY BUILDER
# =============================================================================

def _build_ribbon_strip(spine: np.ndarray, lat_l: float, lat_r: float, y: float, color_rgb: Tuple[float, float, float], dashed: bool = False):
    """
    Build a flat quad strip along road spine [(x, z, psi, s), ...]
    between lateral offsets lat_l (left, +X) and lat_r (right, -X).
    Keeps road asphalt continuous around tight turns without sidewalk fold-over.
    """
    verts = []
    n = len(spine)
    pts_l = np.zeros((n, 3), dtype=np.float64)
    pts_r = np.zeros((n, 3), dtype=np.float64)
    for i in range(n):
        x, z, psi, _ = spine[i]
        c, sn = math.cos(psi), math.sin(psi)
        pts_l[i] = (x + lat_l * c, y, z - lat_l * sn)
        pts_r[i] = (x + lat_r * c, y, z - lat_r * sn)

    for i in range(n - 1):
        if dashed and (((spine[i, 3] % 8.0) + 8.0) % 8.0) > 3.6:
            continue
        # Skip sidewalk/outer strips on the inside of an ultra-tight turn so they never overlap the road
        if 0 < i < n - 1:
            dpsi = ((spine[i + 1, 2] - spine[i - 1, 2] + math.pi) % (2.0 * math.pi)) - math.pi
            ds = max(0.5, spine[i + 1, 3] - spine[i - 1, 3])
            kappa = dpsi / ds
            # If entire strip sits strictly on the inside of a tight turn radius, skip folding quad
            if kappa > 0.05 and min(lat_l, lat_r) > 0.85 / kappa:
                continue
            if kappa < -0.05 and max(lat_l, lat_r) < 0.85 / kappa:
                continue
        p0l, p0r, p1l, p1r = pts_l[i], pts_r[i], pts_l[i + 1], pts_r[i + 1]
        for p in (p0l, p0r, p1r, p0l, p1r, p1l):
            verts.append((*p, 0.0, 1.0, 0.0, *color_rgb))
    return verts


def _build_raised_curb(spine: np.ndarray, lat_inner: float, lat_outer: float, h_curb: float, top_col, side_col):
    """Build a 3D raised sidewalk slab with crisp vertical curb lip facing the road."""
    verts = []
    # Top surface
    verts.extend(_build_ribbon_strip(spine, lat_inner, lat_outer, h_curb, top_col, dashed=False))
    # Vertical inner curb face along lat_inner
    n = len(spine)
    sign_n = -1.0 if lat_inner > 0 else 1.0  # normal faces toward road center
    for i in range(n - 1):
        x0, z0, psi0, _ = spine[i]
        x1, z1, psi1, _ = spine[i + 1]
        c0, sn0 = math.cos(psi0), math.sin(psi0)
        c1, sn1 = math.cos(psi1), math.sin(psi1)
        nx, nz = sign_n * c0, -sign_n * sn0

        b0 = (x0 + lat_inner * c0, 0.0,    z0 - lat_inner * sn0)
        t0 = (x0 + lat_inner * c0, h_curb, z0 - lat_inner * sn0)
        b1 = (x1 + lat_inner * c1, 0.0,    z1 - lat_inner * sn1)
        t1 = (x1 + lat_inner * c1, h_curb, z1 - lat_inner * sn1)
        for p in (b0, t0, t1, b0, t1, b1):
            verts.append((*p, nx, 0.0, nz, *side_col))
    return verts


def build_static_world_road_mesh(scene: dict, theme: str = "light") -> np.ndarray:
    """Build all static road slabs, raised sidewalks, lane markings, and crosswalks into one fast VBO."""
    spine = np.array(scene["road_spine"], dtype=np.float64)
    is_dark = (theme == "dark")

    road_col     = (0.115, 0.132, 0.165) if is_dark else (0.755, 0.778, 0.812)
    shoulder_col = (0.095, 0.112, 0.142) if is_dark else (0.715, 0.740, 0.778)
    walk_top     = (0.145, 0.168, 0.205) if is_dark else (0.858, 0.872, 0.892)
    walk_side    = (0.195, 0.225, 0.275) if is_dark else (0.665, 0.692, 0.735)
    white_col    = (0.82,  0.86,  0.94)  if is_dark else (0.985, 0.990, 1.000)
    yellow_col   = (0.96,  0.74,  0.20)  if is_dark else (0.95,  0.75,  0.18)

    # Determine road half-widths from detected lane offsets (generous clean urban width)
    lanes = scene.get("lanes", [])
    max_l = max([6.8] + [ln["offset_m"] + 1.5 for ln in lanes if ln["offset_m"] > 0])
    max_r = max([6.8] + [-ln["offset_m"] + 1.5 for ln in lanes if ln["offset_m"] < 0])
    road_l = min(9.2, max_l)
    road_r = min(9.2, max_r)

    verts = []
    # Main asphalt road surface
    verts.extend(_build_ribbon_strip(spine, road_l, -road_r, 0.005, road_col))
    # Subtle outer bike/gutter strips
    verts.extend(_build_ribbon_strip(spine, road_l, road_l - 1.1, 0.008, shoulder_col))
    verts.extend(_build_ribbon_strip(spine, -road_r + 1.1, -road_r, 0.008, shoulder_col))

    # Raised architectural 3D sidewalks on both sides
    verts.extend(_build_raised_curb(spine, road_l, road_l + 4.8, 0.16, walk_top, walk_side))
    verts.extend(_build_raised_curb(spine, -road_r, -road_r - 4.8, 0.16, walk_top, walk_side))

    # Detected lane markings!
    for ln in lanes:
        off = float(ln["offset_m"])
        col = yellow_col if ln["color"] == "yellow" else white_col
        dashed = (ln["style"] == "dashed")
        hw = 0.095 if ln["color"] == "yellow" else 0.085
        if ln["color"] == "yellow":
            # Authentic double-yellow center divider when solid yellow
            verts.extend(_build_ribbon_strip(spine, off + 0.13, off + 0.03, 0.018, col, dashed=False))
            verts.extend(_build_ribbon_strip(spine, off - 0.03, off - 0.13, 0.018, col, dashed=False))
        else:
            verts.extend(_build_ribbon_strip(spine, off + hw, off - hw, 0.018, col, dashed=dashed))

    # Crosswalk zebra stripes at detected world coordinates
    for xw_obj in scene.get("crosswalks", []):
        cx, cz, yaw = xw_obj["xw"], xw_obj["zw"], xw_obj["yaw"]
        c, s = math.cos(yaw), math.sin(yaw)
        stripe_len = 3.2
        for lat in np.arange(-road_r + 0.8, road_l - 0.8, 1.05):
            sw = 0.42
            pts_loc = [
                (lat - sw * 0.5, -stripe_len * 0.5),
                (lat + sw * 0.5, -stripe_len * 0.5),
                (lat + sw * 0.5,  stripe_len * 0.5),
                (lat - sw * 0.5,  stripe_len * 0.5),
            ]
            pts_w = [(cx + lx * c + lz * s, 0.022, cz - lx * s + lz * c) for lx, lz in pts_loc]
            for p in (pts_w[0], pts_w[1], pts_w[2], pts_w[0], pts_w[2], pts_w[3]):
                verts.append((*p, 0.0, 1.0, 0.0, *white_col))

    return np.array(verts, dtype=np.float32)


# =============================================================================
# TRACK INTERPOLATION HELPER
# =============================================================================

def sample_tracks_at_frame(tracks: List[dict], frame_idx: int) -> List[dict]:
    """Interpolate all smoothed 3D world tracks at exact video frame_idx."""
    active = []
    for tr in tracks:
        kfs = tr["kfs"]
        if frame_idx < kfs[0][0] or frame_idx > kfs[-1][0]:
            continue
        # Binary search
        lo, hi = 0, len(kfs) - 1
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            if kfs[mid][0] <= frame_idx:
                lo = mid
            else:
                hi = mid
        k0, k1 = kfs[lo], kfs[hi]
        span = max(1, k1[0] - k0[0])
        t = (frame_idx - k0[0]) / float(span)
        t = max(0.0, min(1.0, t))

        xw = k0[1] + (k1[1] - k0[1]) * t
        zw = k0[2] + (k1[2] - k0[2]) * t
        # Shortest-arc yaw interpolation
        dyaw = ((k1[3] - k0[3] + math.pi) % (2.0 * math.pi)) - math.pi
        yaw = k0[3] + dyaw * t
        brk = bool(k0[4] or (t > 0.5 and k1[4]))
        tlc = k0[5] if t < 0.5 else k1[5]
        # Smooth 8-frame fade-in / fade-out so newly detected vehicles glide in cleanly without popping!
        fade_in = min(1.0, (frame_idx - kfs[0][0] + 1) / 8.0)
        fade_out = min(1.0, (kfs[-1][0] - frame_idx + 1) / 8.0)
        fade = max(0.05, min(fade_in, fade_out))
        active.append({
            "id": tr["id"],
            "cls": tr["cls"],
            "xw": xw,
            "zw": zw,
            "yaw": yaw,
            "braking": brk,
            "tl_color": tlc,
            "fade": fade,
        })
    return active


# =============================================================================
# MAIN TESLA FSD 15 MODERNGL RENDERER
# =============================================================================

class TeslaFSDWorldRenderer:
    def __init__(self, scene: dict, width: int = 1920, height: int = 1080, theme: str = "light", samples: int = 4):
        self.scene = scene
        self.width = width
        self.height = height
        self.theme = theme
        self.is_dark = 1.0 if theme == "dark" else 0.0
        self.steer_ratio = 14.5
        self.wheelbase = 2.88

        self.ctx = moderngl.create_standalone_context()
        self.ctx.enable(moderngl.DEPTH_TEST | moderngl.BLEND)
        self.ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA

        # MSAA Offscreen FBO + Resolve FBO
        self.fbo_msaa = self.ctx.framebuffer(
            color_attachments=[self.ctx.renderbuffer((width, height), components=4, samples=samples)],
            depth_attachment=self.ctx.depth_renderbuffer((width, height), samples=samples),
        )
        self.tex_resolve = self.ctx.texture((width, height), 4)
        self.fbo_resolve = self.ctx.framebuffer(color_attachments=[self.tex_resolve])

        # Compile shader programs
        self.prog_ground = self.ctx.program(vertex_shader=GROUND_VS, fragment_shader=GROUND_FS)
        self.prog_road   = self.ctx.program(vertex_shader=WORLD_MESH_VS, fragment_shader=WORLD_MESH_FS)
        self.prog_obj    = self.ctx.program(vertex_shader=OBJ_VS, fragment_shader=OBJ_FS)
        self.prog_shadow = self.ctx.program(vertex_shader=SHADOW_VS, fragment_shader=SHADOW_FS)
        self.prog_ribbon = self.ctx.program(vertex_shader=RIBBON_VS, fragment_shader=RIBBON_FS)

        # Theme palette
        if theme == "dark":
            self.fog_col = (0.055, 0.068, 0.095)
            self.ground_col = (0.070, 0.084, 0.112)
            self.grid_col = (0.18, 0.25, 0.36)
        else:
            self.fog_col = (0.935, 0.947, 0.965)
            self.ground_col = (0.885, 0.898, 0.916)
            self.grid_col = (0.76, 0.79, 0.84)

        self.fog_start = 42.0
        self.fog_end = 105.0

        # 1. Endless ground plane quad centered dynamically on ego vehicle
        g_sz = 180.0
        g_verts = np.array([
            -g_sz, 0.0, -g_sz,   g_sz, 0.0, -g_sz,   g_sz, 0.0, g_sz,
            -g_sz, 0.0, -g_sz,   g_sz, 0.0,  g_sz,  -g_sz, 0.0, g_sz,
        ], dtype=np.float32)
        self.vao_ground = self.ctx.simple_vertex_array(self.prog_ground, self.ctx.buffer(g_verts.tobytes()), "in_pos")

        # 2. Static global world road + sidewalk + lane lines + crosswalks VAO
        road_data = build_static_world_road_mesh(scene, theme=theme)
        self.vao_road = self.ctx.vertex_array(
            self.prog_road,
            [(self.ctx.buffer(road_data.tobytes()), "3f 3f 3f", "in_pos", "in_normal", "in_color")],
        )

        # 3. Unit contact shadow / target ring quad
        sq = np.array([-1, -1, 1, -1, 1, 1, -1, -1, 1, 1, -1, 1], dtype=np.float32)
        self.vao_shadow = self.ctx.simple_vertex_array(self.prog_shadow, self.ctx.buffer(sq.tobytes()), "in_quad")

        # 4. Dynamic FSD Blue Path Ribbon VBO (60 segments * 6 verts * 5 floats)
        self.ribbon_n_seg = 56
        self.ribbon_vbo = self.ctx.buffer(reserve=self.ribbon_n_seg * 6 * 5 * 4)
        self.vao_ribbon = self.ctx.vertex_array(
            self.prog_ribbon,
            [(self.ribbon_vbo, "3f 2f", "in_pos", "in_uv")],
        )

        # 5. Ego Tesla Model 3/Y VAOs
        self.tesla = build_tesla_model()
        self.ego_vaos = {k: self._make_obj_vao(v, n, f) for k, (v, n, f) in self.tesla["static_parts"].items()}
        self.wheel_vaos = {
            side: {k: self._make_obj_vao(v, n, f) for k, (v, n, f) in parts.items()}
            for side, parts in self.tesla["wheel_meshes"].items()
        }

        # 6. FSD World Assets (sedan, suv, truck, bus, rider, pedestrian, cone, tree, streetlight, traffic_light, building)
        raw_assets = build_all_fsd_assets()
        self.asset_vaos: Dict[str, Dict[str, moderngl.VertexArray]] = {
            cls_name: {part: self._make_obj_vao(v, n, f) for part, (v, n, f) in parts.items()}
            for cls_name, parts in raw_assets.items()
        }

        self.wheel_spin_rad = 0.0

    def _make_obj_vao(self, verts: np.ndarray, norms: np.ndarray, faces: np.ndarray):
        inter = np.hstack([verts.astype(np.float32), norms.astype(np.float32)])
        vbo = self.ctx.buffer(inter.tobytes())
        ibo = self.ctx.buffer(faces.astype(np.uint32).ravel().tobytes())
        return self.ctx.vertex_array(self.prog_obj, [(vbo, "3f 3f", "in_pos", "in_normal")], ibo)

    def _build_predicted_path_ribbon(self, ego_idx: int, half_width: float = 0.86) -> int:
        """
        Build Tesla FSD luminous blue ribbon extending 36m ahead along the real
        future integrated ego trajectory (smoothly curving into turns & lane changes!).
        """
        frames = self.scene["ego_frames"]
        cur = frames[ego_idx]
        ex, ez, psi = cur["ex"], cur["ez"], cur["psi"]

        # Collect future world points along real driving trajectory up to 36m ahead
        pts = [(ex, ez, psi, 0.0)]
        cum_d = 0.0
        px, pz = ex, ez
        last_psi = psi

        # Start slightly ahead of nose (+1.9m)
        for k in range(ego_idx + 1, len(frames)):
            nf = frames[k]
            d = math.hypot(nf["ex"] - px, nf["ez"] - pz)
            if d >= 0.65:
                cum_d += d
                px, pz, last_psi = nf["ex"], nf["ez"], nf["psi"]
                pts.append((px, pz, last_psi, cum_d))
                if cum_d >= 36.0:
                    break

        # If near end of clip or car stopped, extrapolate cleanly using current steering curvature!
        delta = -math.radians(cur["steer"] / self.steer_ratio)
        kappa = math.tan(delta) / self.wheelbase
        # Gentle curvature damping so stopped high steering doesn't coil in circles
        if abs(cur["v"]) < 0.8:
            kappa *= 0.65
        while cum_d < 36.0 and len(pts) < self.ribbon_n_seg + 1:
            step = 0.75
            psi_mid = last_psi + 0.5 * step * kappa
            px += step * math.sin(psi_mid)
            pz += step * math.cos(psi_mid)
            last_psi += step * kappa
            kappa *= 0.96  # smoothly relax extrapolated curve
            cum_d += step
            pts.append((px, pz, last_psi, cum_d))

        # Resample to exact self.ribbon_n_seg segments from d=2.1m to d=35.0m
        ds_arr = np.array([p[3] for p in pts])
        xs_arr = np.array([p[0] for p in pts])
        zs_arr = np.array([p[1] for p in pts])
        ps_arr = np.unwrap(np.array([p[2] for p in pts]))

        target_ds = np.linspace(2.0, min(35.0, ds_arr[-1]), self.ribbon_n_seg + 1)
        rx = np.interp(target_ds, ds_arr, xs_arr)
        rz = np.interp(target_ds, ds_arr, zs_arr)
        rp = np.interp(target_ds, ds_arr, ps_arr)

        verts = []
        y_rib = 0.036
        n_seg = len(target_ds) - 1
        for i in range(n_seg):
            v0 = i / float(n_seg)
            v1 = (i + 1) / float(n_seg)
            # Slight graceful taper wider -> slightly narrower far away
            hw0 = half_width * (1.0 - 0.12 * v0)
            hw1 = half_width * (1.0 - 0.12 * v1)
            c0, s0 = math.cos(rp[i]), math.sin(rp[i])
            c1, s1 = math.cos(rp[i + 1]), math.sin(rp[i + 1])

            p0l = (rx[i] + hw0 * c0, y_rib, rz[i] - hw0 * s0, 1.0, v0)
            p0r = (rx[i] - hw0 * c0, y_rib, rz[i] + hw0 * s0, -1.0, v0)
            p1l = (rx[i + 1] + hw1 * c1, y_rib, rz[i + 1] - hw1 * s1, 1.0, v1)
            p1r = (rx[i + 1] - hw1 * c1, y_rib, rz[i + 1] + hw1 * s1, -1.0, v1)
            verts.extend([p0l, p0r, p1r, p0l, p1r, p1l])

        buf = np.array(verts, dtype=np.float32)
        self.ribbon_vbo.write(buf.tobytes())
        return len(verts)

    def _draw_shadow(self, vp_bytes: bytes, xw: float, zw: float, yaw: float, rx: float, rz: float, color=(0.05, 0.07, 0.11), strength=0.42, ring_mode=0.0):
        m = mat4_pos_yaw_scale(xw, 0.0, zw, yaw, rx, 1.0, rz)
        self.prog_shadow["u_vp"].write(vp_bytes)
        self.prog_shadow["u_model"].write(m.T.astype(np.float32).tobytes())
        self.prog_shadow["u_color"].value = color
        self.prog_shadow["u_strength"].value = float(strength)
        self.prog_shadow["u_ring_mode"].value = float(ring_mode)
        self.vao_shadow.render(moderngl.TRIANGLES)

    def _set_obj_mat(self, base_col, metallic=0.12, roughness=0.45, clearcoat=0.25, emissive=(0.0, 0.0, 0.0), opacity=1.0, is_building=0.0):
        self.prog_obj["u_base_color"].value = base_col
        self.prog_obj["u_metallic"].value = float(metallic)
        self.prog_obj["u_roughness"].value = float(roughness)
        self.prog_obj["u_clearcoat"].value = float(clearcoat)
        self.prog_obj["u_emissive"].value = emissive
        self.prog_obj["u_opacity"].value = float(opacity)
        self.prog_obj["u_is_building"].value = float(is_building)

    def render_frame(
        self,
        ego_idx: int,
        eye_local: Tuple[float, float, float],
        target_local: Tuple[float, float, float],
        fov_y_deg: float = 46.0,
    ) -> Tuple[np.ndarray, dict]:
        """
        Render one full 1080p Tesla FSD 15 3D World frame!
        eye_local & target_local are in Ego Vehicle Coordinates (+X left, +Y up, +Z forward)
        and transformed smoothly into Global World Coordinates.
        Returns (frame_bgr, frame_stats_dict).
        """
        ef = self.scene["ego_frames"][ego_idx]
        ex, ez, psi = ef["ex"], ef["ez"], ef["psi"]
        t_sec = ef["t"]
        fps = self.scene["meta"]["fps"]
        dt = 1.0 / fps

        # Advance wheel rotation
        self.wheel_spin_rad += (ef["v"] * dt) / 0.345
        delta_rad = -math.radians(ef["steer"] / self.steer_ratio)

        # Transform local camera eye & target into Global World Space
        c, s = math.cos(psi), math.sin(psi)
        eye_w = (ex + eye_local[0] * c + eye_local[2] * s, eye_local[1], ez - eye_local[0] * s + eye_local[2] * c)
        tgt_w = (ex + target_local[0] * c + target_local[2] * s, target_local[1], ez - target_local[0] * s + target_local[2] * c)

        proj = mat4_perspective(fov_y_deg, self.width / float(self.height), 0.2, 220.0)
        view = mat4_look_at(eye_w, tgt_w)
        vp = proj @ view
        vp_bytes = vp.T.astype(np.float32).tobytes()

        self.fbo_msaa.use()
        self.ctx.viewport = (0, 0, self.width, self.height)
        self.ctx.enable(moderngl.DEPTH_TEST)
        self.ctx.enable(moderngl.BLEND)
        self.ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
        self.ctx.clear(self.fog_col[0], self.fog_col[1], self.fog_col[2], 1.0)

        # ---- 1. ENDLESS WORLD GROUND PLANE ----
        self.prog_ground["u_vp"].write(vp_bytes)
        self.prog_ground["u_center_xz"].value = (float(ex), float(ez))
        self.prog_ground["u_ego_pos"].value = (float(ex), 0.0, float(ez))
        self.prog_ground["u_ground_col"].value = self.ground_col
        self.prog_ground["u_grid_col"].value = self.grid_col
        self.prog_ground["u_fog_col"].value = self.fog_col
        self.prog_ground["u_fog_start"].value = self.fog_start
        self.prog_ground["u_fog_end"].value = self.fog_end
        self.vao_ground.render(moderngl.TRIANGLES)

        # ---- 2. STATIC ROAD + RAISED SIDEWALKS + LANES + CROSSWALKS ----
        self.prog_road["u_vp"].write(vp_bytes)
        self.prog_road["u_ego_pos"].value = (float(ex), 0.0, float(ez))
        self.prog_road["u_fog_col"].value = self.fog_col
        self.prog_road["u_fog_start"].value = self.fog_start
        self.prog_road["u_fog_end"].value = self.fog_end
        self.prog_road["u_is_dark"].value = self.is_dark
        self.vao_road.render(moderngl.TRIANGLES)

        # ---- 3. LUMINOUS TESLA FSD BLUE PREDICTED PATH RIBBON ----
        n_rib_verts = self._build_predicted_path_ribbon(ego_idx)
        self.ctx.depth_mask = False
        self.prog_ribbon["u_vp"].write(vp_bytes)
        self.prog_ribbon["u_time"].value = float(t_sec)
        self.prog_ribbon["u_speed"].value = float(abs(ef["v"]))
        self.prog_ribbon["u_blinker_l"].value = float(ef["bL"])
        self.prog_ribbon["u_blinker_r"].value = float(ef["bR"])
        self.prog_ribbon["u_is_dark"].value = self.is_dark
        self.vao_ribbon.render(moderngl.TRIANGLES, vertices=n_rib_verts)

        # ---- 4. SAMPLE ACTIVE 3D TRACKS, DE-OVERLAP VEHICLES & FIND LEAD VEHICLE ----
        raw_objs = sample_tracks_at_frame(self.scene["tracks"], ef["f"])
        # Non-overlapping vehicle separation (prevents double-detected parked cars clipping bumpers)
        active_objs = []
        placed_vehs = []
        # Sort by track id (older established tracks first)
        for obj in sorted(raw_objs, key=lambda o: o["id"]):
            cls = obj["cls"]
            if cls in ("sedan", "suv", "truck", "bus"):
                dx_e, dz_e = obj["xw"] - ex, obj["zw"] - ez
                xv_e = dx_e * c - dz_e * s
                zv_e = dx_e * s + dz_e * c
                # Class-aware bounding box clearance so trucks/buses directly behind never clip ego Tesla
                ego_lon = 4.65 + (2.1 if cls == "truck" else (3.6 if cls == "bus" else 0.0))
                ego_lat = 2.05 + (0.35 if cls in ("truck", "bus") else 0.0)
                if abs(xv_e) < ego_lat and abs(zv_e) < ego_lon:
                    continue
                too_close = False
                for pv in placed_vehs:
                    ddx = obj["xw"] - pv["xw"]
                    ddz = obj["zw"] - pv["zw"]
                    # Project onto vehicle heading to check longitudinal vs lateral clearance
                    cp, sp = math.cos(pv["yaw"]), math.sin(pv["yaw"])
                    lat_d = abs(ddx * cp - ddz * sp)
                    lon_d = abs(ddx * sp + ddz * cp)
                    if lat_d < 1.95 and lon_d < 4.45:
                        too_close = True
                        break
                if too_close:
                    continue
                placed_vehs.append(obj)
            active_objs.append(obj)
        lead_id = -1
        best_lead_z = 999.0
        for obj in active_objs:
            if obj["cls"] in ("sedan", "suv", "truck", "bus"):
                dx, dz = obj["xw"] - ex, obj["zw"] - ez
                xv = dx * c - dz * s
                zv = dx * s + dz * c
                if 3.2 < zv < 36.0 and abs(xv) < 1.95 and zv < best_lead_z:
                    best_lead_z = zv
                    lead_id = obj["id"]

        # Draw soft ambient-occlusion ground shadows under Ego Tesla, Traffic Objects, and Trees
        sh_col = (0.02, 0.03, 0.05) if self.is_dark > 0.5 else (0.14, 0.17, 0.24)
        sh_str = 0.65 if self.is_dark > 0.5 else 0.42
        self._draw_shadow(vp_bytes, ex, ez, psi, 1.38, 2.82, sh_col, sh_str * 1.15)
        # Subtle FSD active blue halo ring beneath ego Tesla
        self._draw_shadow(vp_bytes, ex, ez, psi, 1.78, 3.22, (0.16, 0.58, 1.0), 0.20, ring_mode=1.0)

        for obj in active_objs:
            dist = math.hypot(obj["xw"] - ex, obj["zw"] - ez)
            if dist > 85.0:
                continue
            cls = obj["cls"]
            if cls == "traffic_light":
                continue
            dims = {
                "sedan": (1.28, 2.65),
                "suv": (1.35, 2.75),
                "truck": (1.60, 3.85),
                "bus": (1.72, 5.40),
                "rider": (0.62, 1.18),
                "pedestrian": (0.48, 0.48),
                "cone": (0.34, 0.34),
            }.get(cls, (1.1, 2.2))
            self._draw_shadow(vp_bytes, obj["xw"], obj["zw"], obj["yaw"], dims[0], dims[1], sh_col, sh_str * obj.get("fade", 1.0))
            if obj["id"] == lead_id:
                # Iconic subtle Tesla FSD blue target-lock indicator under lead vehicle!
                self._draw_shadow(vp_bytes, obj["xw"], obj["zw"], obj["yaw"], dims[0] * 1.28, dims[1] * 1.18, (0.12, 0.56, 1.0), 0.65 * obj.get("fade", 1.0), ring_mode=1.0)

        for tr_obj in self.scene.get("trees", []):
            if math.hypot(tr_obj["xw"] - ex, tr_obj["zw"] - ez) < 92.0:
                r = 1.65 * tr_obj["scale"]
                self._draw_shadow(vp_bytes, tr_obj["xw"], tr_obj["zw"], 0.0, r, r, sh_col, sh_str * 0.65)

        self.ctx.depth_mask = True

        # ---- 5. SETUP STUDIO PBR OBJECT SHADER ----
        self.prog_obj["u_vp"].write(vp_bytes)
        self.prog_obj["u_eye_pos"].value = tuple(float(v) for v in eye_w)
        self.prog_obj["u_ego_pos"].value = (float(ex), 0.0, float(ez))
        self.prog_obj["u_is_dark"].value = self.is_dark
        self.prog_obj["u_fog_col"].value = self.fog_col
        self.prog_obj["u_fog_start"].value = self.fog_start
        self.prog_obj["u_fog_end"].value = self.fog_end

        # ---- 6. DRAW ROADSIDE TREES & STREETLIGHTS ----
        trunk_col = (0.34, 0.38, 0.45) if self.is_dark > 0.5 else (0.58, 0.59, 0.61)
        crown_col = (0.20, 0.32, 0.30) if self.is_dark > 0.5 else (0.74, 0.81, 0.76)
        for tr_obj in self.scene.get("trees", []):
            if math.hypot(tr_obj["xw"] - ex, tr_obj["zw"] - ez) > 95.0:
                continue
            sc = tr_obj["scale"]
            m = mat4_pos_yaw_scale(tr_obj["xw"], 0.14, tr_obj["zw"], 0.0, sc, sc, sc)
            self.prog_obj["u_model"].write(m.T.astype(np.float32).tobytes())
            self._set_obj_mat(trunk_col, metallic=0.0, roughness=0.85, clearcoat=0.0)
            self.asset_vaos["tree"]["trunk"].render(moderngl.TRIANGLES)
            self._set_obj_mat(crown_col, metallic=0.0, roughness=0.78, clearcoat=0.0)
            self.asset_vaos["tree"]["crown"].render(moderngl.TRIANGLES)

        pole_col = (0.30, 0.34, 0.40) if self.is_dark > 0.5 else (0.56, 0.60, 0.66)
        for sl in self.scene.get("streetlights", []):
            if math.hypot(sl["xw"] - ex, sl["zw"] - ez) > 95.0:
                continue
            m = mat4_pos_yaw_scale(sl["xw"], 0.14, sl["zw"], sl["yaw"])
            self.prog_obj["u_model"].write(m.T.astype(np.float32).tobytes())
            self._set_obj_mat(pole_col, metallic=0.5, roughness=0.35, clearcoat=0.2)
            self.asset_vaos["streetlight"]["pole"].render(moderngl.TRIANGLES)
            lamp_em = (1.1, 1.0, 0.75) if self.is_dark > 0.5 else (0.15, 0.15, 0.15)
            self._set_obj_mat((0.92, 0.92, 0.88), metallic=0.1, roughness=0.2, clearcoat=0.3, emissive=lamp_em)
            self.asset_vaos["streetlight"]["lamp"].render(moderngl.TRIANGLES)

        # ---- 7. DRAW DETECTED 3D TRAFFIC PARTICIPANTS ----
        veh_body_col = (0.64, 0.69, 0.76) if self.is_dark > 0.5 else (0.85, 0.87, 0.90)
        lead_body_col = (0.52, 0.72, 0.95) if self.is_dark > 0.5 else (0.72, 0.84, 0.98)
        veh_glass_col = (0.10, 0.13, 0.18) if self.is_dark > 0.5 else (0.28, 0.32, 0.38)
        tire_col = (0.12, 0.13, 0.15) if self.is_dark > 0.5 else (0.22, 0.24, 0.27)
        vru_col = (0.76, 0.82, 0.90) if self.is_dark > 0.5 else (0.34, 0.39, 0.46)

        counts = {"vehicles": 0, "riders": 0, "pedestrians": 0}
        for obj in active_objs:
            dist = math.hypot(obj["xw"] - ex, obj["zw"] - ez)
            if dist > 88.0:
                continue
            cls = obj["cls"]
            fade = float(obj.get("fade", 1.0))
            m = mat4_pos_yaw_scale(obj["xw"], 0.0, obj["zw"], obj["yaw"])
            self.prog_obj["u_model"].write(m.T.astype(np.float32).tobytes())

            if cls in ("sedan", "suv", "truck", "bus"):
                counts["vehicles"] += 1
                is_lead = (obj["id"] == lead_id)
                b_col = lead_body_col if is_lead else veh_body_col
                self._set_obj_mat(b_col, metallic=0.18, roughness=0.28, clearcoat=0.65, opacity=fade)
                self.asset_vaos[cls]["body"].render(moderngl.TRIANGLES)
                self._set_obj_mat(veh_glass_col, metallic=0.10, roughness=0.10, clearcoat=0.90, opacity=fade)
                self.asset_vaos[cls]["glass"].render(moderngl.TRIANGLES)
                self._set_obj_mat(tire_col, metallic=0.0, roughness=0.85, clearcoat=0.0, opacity=fade)
                self.asset_vaos[cls]["wheels"].render(moderngl.TRIANGLES)
                brk_em = (2.1, 0.14, 0.08) if obj["braking"] else (0.45, 0.04, 0.03)
                self._set_obj_mat((0.68, 0.06, 0.05), metallic=0.1, roughness=0.2, clearcoat=0.6, emissive=brk_em, opacity=fade)
                self.asset_vaos[cls]["taillights"].render(moderngl.TRIANGLES)

            elif cls == "rider":
                counts["riders"] += 1
                self._set_obj_mat(vru_col, metallic=0.12, roughness=0.42, clearcoat=0.30, opacity=fade)
                self.asset_vaos["rider"]["body"].render(moderngl.TRIANGLES)
                self._set_obj_mat(tire_col, metallic=0.0, roughness=0.85, clearcoat=0.0, opacity=fade)
                self.asset_vaos["rider"]["wheels"].render(moderngl.TRIANGLES)
                self._set_obj_mat((0.8, 0.1, 0.08), emissive=(0.8, 0.08, 0.05), opacity=fade)
                self.asset_vaos["rider"]["taillights"].render(moderngl.TRIANGLES)

            elif cls == "pedestrian":
                counts["pedestrians"] += 1
                self._set_obj_mat(vru_col, metallic=0.05, roughness=0.55, clearcoat=0.15, opacity=fade)
                self.asset_vaos["pedestrian"]["body"].render(moderngl.TRIANGLES)

            elif cls == "cone":
                self._set_obj_mat((0.98, 0.40, 0.06), metallic=0.0, roughness=0.40, clearcoat=0.25, emissive=(0.18, 0.06, 0.0), opacity=fade)
                self.asset_vaos["cone"]["orange"].render(moderngl.TRIANGLES)
                self._set_obj_mat((0.96, 0.97, 0.99), metallic=0.0, roughness=0.30, clearcoat=0.3, opacity=fade)
                self.asset_vaos["cone"]["white"].render(moderngl.TRIANGLES)

            elif cls == "traffic_light":
                tl_c = obj["tl_color"]
                self._set_obj_mat(pole_col, metallic=0.45, roughness=0.35, clearcoat=0.2)
                self.asset_vaos["traffic_light"]["pole"].render(moderngl.TRIANGLES)
                self._set_obj_mat((0.15, 0.16, 0.18), metallic=0.2, roughness=0.4)
                self.asset_vaos["traffic_light"]["housing"].render(moderngl.TRIANGLES)
                # 3 signal lenses
                self._set_obj_mat((0.35, 0.05, 0.05), emissive=(2.2, 0.12, 0.08) if tl_c == "red" else (0.0, 0.0, 0.0))
                self.asset_vaos["traffic_light"]["red"].render(moderngl.TRIANGLES)
                self._set_obj_mat((0.35, 0.25, 0.04), emissive=(2.2, 1.55, 0.08) if tl_c == "yellow" else (0.0, 0.0, 0.0))
                self.asset_vaos["traffic_light"]["yellow"].render(moderngl.TRIANGLES)
                self._set_obj_mat((0.05, 0.30, 0.12), emissive=(0.12, 2.2, 0.55) if tl_c == "green" else (0.0, 0.0, 0.0))
                self.asset_vaos["traffic_light"]["green"].render(moderngl.TRIANGLES)

        # ---- 8. DRAW DETAILED PEARL WHITE EGO TESLA MODEL 3/Y ----
        blink_wave = 1.0 if (math.sin(t_sec * 2.0 * math.pi * 1.65) > -0.1) else 0.0
        bl_on = (ef["bL"] == 1 and blink_wave > 0.5)
        br_on = (ef["bR"] == 1 and blink_wave > 0.5)
        brk_on = (ef["brk"] == 1)

        # Wheels (spinning + steering live!)
        for w_name, (lx, ly, lz, side_sign, is_front) in self.tesla["wheel_positions"].items():
            side_key = "left" if side_sign > 0 else "right"
            m_w = mat4_wheel_in_world(ex, ez, psi, lx, ly, lz, delta_rad if is_front else 0.0, self.wheel_spin_rad)
            self.prog_obj["u_model"].write(m_w.T.astype(np.float32).tobytes())
            self._set_obj_mat((0.10, 0.105, 0.115), metallic=0.0, roughness=0.85, clearcoat=0.0)
            self.wheel_vaos[side_key]["tire"].render(moderngl.TRIANGLES)
            self._set_obj_mat((0.26, 0.29, 0.34), metallic=0.82, roughness=0.22, clearcoat=0.65)
            self.wheel_vaos[side_key]["rim"].render(moderngl.TRIANGLES)
            self._set_obj_mat((0.82, 0.12, 0.12), metallic=0.35, roughness=0.30, clearcoat=0.70)
            self.wheel_vaos[side_key]["caliper"].render(moderngl.TRIANGLES)

        # Ego Tesla body & lights
        m_ego = mat4_pos_yaw_scale(ex, 0.0, ez, psi)
        self.prog_obj["u_model"].write(m_ego.T.astype(np.float32).tobytes())
        ego_mats = {
            "trim":       ((0.08, 0.09, 0.10), 0.18, 0.40, 0.25, (0.0, 0.0, 0.0)),
            "plate":      ((0.20, 0.72, 0.36), 0.10, 0.35, 0.35, (0.03, 0.08, 0.04)),
            "body":       ((0.96, 0.97, 0.985), 0.25, 0.14, 1.00, (0.0, 0.0, 0.0)),
            "glass":      ((0.07, 0.10, 0.15), 0.12, 0.06, 1.00, (0.0, 0.0, 0.0)),
            "headlights": ((0.96, 0.98, 1.00), 0.10, 0.10, 0.90, (1.45, 1.55, 1.75)),
            "taillights": ((0.60, 0.04, 0.04), 0.10, 0.14, 0.85, (2.2, 0.12, 0.06) if brk_on else (0.75, 0.04, 0.03)),
            "blinker_l":  ((0.96, 0.56, 0.05) if bl_on else (0.30, 0.20, 0.07), 0.10, 0.15, 0.70, (2.3, 1.2, 0.05) if bl_on else (0.0, 0.0, 0.0)),
            "blinker_r":  ((0.96, 0.56, 0.05) if br_on else (0.30, 0.20, 0.07), 0.10, 0.15, 0.70, (2.3, 1.2, 0.05) if br_on else (0.0, 0.0, 0.0)),
        }
        for part_name, (col, met, rough, cc, em) in ego_mats.items():
            self._set_obj_mat(col, metallic=met, roughness=rough, clearcoat=cc, emissive=em)
            self.ego_vaos[part_name].render(moderngl.TRIANGLES)

        # ---- 9. DRAW ARCHITECTURAL 3D WORLD MAP BUILDINGS (CRISP MATTE SOLID + PROXIMITY FADE) ----
        bldg_col = (0.21, 0.26, 0.34) if self.is_dark > 0.5 else (0.915, 0.930, 0.952)
        bldg_op = 0.96 if self.is_dark > 0.5 else 0.98
        self.ctx.enable(moderngl.CULL_FACE)
        for b in self.scene.get("buildings", []):
            if math.hypot(b["xw"] - ex, b["zw"] - ez) > 105.0:
                continue
            m_b = mat4_pos_yaw_scale(b["xw"], 0.14, b["zw"], b["yaw"], b["w"], b["h"], b["d"])
            self.prog_obj["u_model"].write(m_b.T.astype(np.float32).tobytes())
            self._set_obj_mat(bldg_col, metallic=0.06, roughness=0.60, clearcoat=0.12, opacity=bldg_op, is_building=1.0)
            self.asset_vaos["building"]["block"].render(moderngl.TRIANGLES)
        self.ctx.disable(moderngl.CULL_FACE)

        # Resolve MSAA -> BGR uint8 frame
        self.ctx.copy_framebuffer(self.fbo_resolve, self.fbo_msaa)
        raw = self.fbo_resolve.read(components=3, alignment=1)
        img_rgb = np.frombuffer(raw, dtype=np.uint8).reshape((self.height, self.width, 3))
        img_bgr = cv2.cvtColor(np.flipud(img_rgb), cv2.COLOR_RGB2BGR)
        return img_bgr, counts

    def release(self):
        self.ctx.release()
