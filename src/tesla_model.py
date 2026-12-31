"""
Procedural High-Poly 3D Tesla Model 3/Y Mesh Generator.

Generates smooth cubic-spline lofted automotive body panels, recessed wheel arches,
sweeping panoramic tinted glass roof, sleek side mirrors, LED headlights, rear
taillights/brake lights, left/right turn signal strips, and 4 articulated multi-spoke
Überturbine wheels (each in local hub coordinates for live wheel spin & steering).

Coordinate System (Y-up, meters, right-handed):
  +X : Left
  +Y : Up (ground Y = 0)
  +Z : Forward
"""

import json
import math
import os
from typing import Dict, List, Tuple
import numpy as np
from scipy.interpolate import CubicSpline


def _compute_smooth_normals(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Compute area-weighted smooth vertex normals for (V, 3) verts and (F, 3) faces."""
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    vn = np.zeros_like(verts, dtype=np.float32)
    np.add.at(vn, faces[:, 0], fn)
    np.add.at(vn, faces[:, 1], fn)
    np.add.at(vn, faces[:, 2], fn)
    norms = np.linalg.norm(vn, axis=1, keepdims=True)
    return (vn / np.maximum(norms, 1e-8)).astype(np.float32)


def _grid_to_mesh(grid_xyz: np.ndarray, wrap_u: bool = False, flip: bool = False) -> Tuple[np.ndarray, np.ndarray]:
    """Convert a (Nu, Nv, 3) surface grid into (verts, faces)."""
    nu, nv, _ = grid_xyz.shape
    verts = grid_xyz.reshape(-1, 3).astype(np.float32)
    faces = []
    u_lim = nu if wrap_u else nu - 1
    for i in range(u_lim):
        i_next = (i + 1) % nu
        for j in range(nv - 1):
            a = i * nv + j
            b = i_next * nv + j
            c = i_next * nv + (j + 1)
            d = i * nv + (j + 1)
            if flip:
                faces.append((a, c, b))
                faces.append((a, d, c))
            else:
                faces.append((a, b, c))
                faces.append((a, c, d))
    return verts, np.array(faces, dtype=np.uint32)


def _merge_parts(part_list: List[Tuple[np.ndarray, np.ndarray]]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Merge multiple (verts, faces) into one (verts, normals, faces) tuple."""
    all_v, all_n, all_f = [], [], []
    offset = 0
    for v, f in part_list:
        if len(v) == 0 or len(f) == 0:
            continue
        v32 = np.asarray(v, dtype=np.float32)
        f32 = np.asarray(f, dtype=np.uint32)
        n32 = _compute_smooth_normals(v32, f32)
        all_v.append(v32)
        all_n.append(n32)
        all_f.append(f32 + offset)
        offset += len(v32)
    if not all_v:
        return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.float32), np.zeros((0, 3), np.uint32)
    return np.vstack(all_v), np.vstack(all_n), np.vstack(all_f)


def _make_box(cx, cy, cz, sx, sy, sz, rot_y=0.0, rot_x=0.0) -> Tuple[np.ndarray, np.ndarray]:
    """Create a clean faceted box (duplicated vertices per face for crisp normals)."""
    hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5
    # 6 faces
    face_defs = [
        ([(-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz)]),    # +Z
        ([(hx, -hy, -hz), (-hx, -hy, -hz), (-hx, hy, -hz), (hx, hy, -hz)]), # -Z
        ([(hx, -hy, hz), (hx, -hy, -hz), (hx, hy, -hz), (hx, hy, hz)]),     # +X
        ([(-hx, -hy, -hz), (-hx, -hy, hz), (-hx, hy, hz), (-hx, hy, -hz)]), # -X
        ([(-hx, hy, hz), (hx, hy, hz), (hx, hy, -hz), (-hx, hy, -hz)]),     # +Y
        ([(-hx, -hy, -hz), (hx, -hy, -hz), (hx, -hy, hz), (-hx, -hy, hz)]), # -Y
    ]
    verts, faces = [], []
    for k, q in enumerate(face_defs):
        base = k * 4
        for p in q:
            verts.append(p)
        faces.append((base, base + 1, base + 2))
        faces.append((base, base + 2, base + 3))
    v = np.array(verts, dtype=np.float32)
    if rot_x != 0.0:
        c, s = math.cos(rot_x), math.sin(rot_x)
        y, z = v[:, 1].copy(), v[:, 2].copy()
        v[:, 1] = c * y - s * z
        v[:, 2] = s * y + c * z
    if rot_y != 0.0:
        c, s = math.cos(rot_y), math.sin(rot_y)
        x, z = v[:, 0].copy(), v[:, 2].copy()
        v[:, 0] = c * x + s * z
        v[:, 2] = -s * x + c * z
    v += np.array([cx, cy, cz], dtype=np.float32)
    return v, np.array(faces, dtype=np.uint32)


def _make_ellipsoid(cx, cy, cz, rx, ry, rz, nu=16, nv=12) -> Tuple[np.ndarray, np.ndarray]:
    us = np.linspace(0, 2 * math.pi, nu, endpoint=False)
    vs = np.linspace(-math.pi * 0.5 + 0.02, math.pi * 0.5 - 0.02, nv)
    grid = np.zeros((nu, nv, 3), dtype=np.float32)
    for i, u in enumerate(us):
        for j, v in enumerate(vs):
            grid[i, j, 0] = cx + rx * math.cos(v) * math.cos(u)
            grid[i, j, 1] = cy + ry * math.sin(v)
            grid[i, j, 2] = cz + rz * math.cos(v) * math.sin(u)
    return _grid_to_mesh(grid, wrap_u=True, flip=False)


def _build_lower_body_and_cabin():
    """
    Build sleek Tesla Model 3 Highland / Model Y body shell, greenhouse glass,
    body roof rails, trim, mirrors, headlights, taillights, and blinkers.
    """
    # Longitudinal control points z from rear bumper (-2.36) to front bumper (+2.36)
    z_ctrl = np.array([-2.36, -2.28, -2.05, -1.75, -1.44, -0.90, -0.10, 0.70, 1.15, 1.44, 1.85, 2.18, 2.32, 2.36])

    # Half-width at beltline (shoulder)
    w_belt_ctrl = np.array([0.46, 0.72, 0.86, 0.92, 0.93, 0.915, 0.91, 0.915, 0.92, 0.925, 0.89, 0.76, 0.55, 0.34])
    # Half-width at rocker/lower edge
    w_low_ctrl  = np.array([0.42, 0.68, 0.83, 0.89, 0.90, 0.89, 0.89, 0.89, 0.89, 0.89, 0.85, 0.72, 0.52, 0.30])
    # Height of lower sill / bumper bottom
    y_bot_ctrl  = np.array([0.36, 0.27, 0.21, 0.17, 0.16, 0.16, 0.16, 0.16, 0.16, 0.16, 0.17, 0.19, 0.24, 0.32])
    # Height of beltline (shoulder / hood / trunk deck)
    y_belt_ctrl = np.array([0.86, 0.97, 1.03, 1.02, 1.00, 0.98, 0.96, 0.94, 0.91, 0.87, 0.80, 0.68, 0.56, 0.48])
    # Centerline height of lower shell (hood crest / trunk deck crest)
    y_top_ctrl  = np.array([0.88, 1.01, 1.06, 1.05, 1.03, 1.00, 0.98, 0.96, 0.94, 0.90, 0.83, 0.70, 0.58, 0.49])

    sp_wb = CubicSpline(z_ctrl, w_belt_ctrl)
    sp_wl = CubicSpline(z_ctrl, w_low_ctrl)
    sp_yb = CubicSpline(z_ctrl, y_bot_ctrl)
    sp_ybl = CubicSpline(z_ctrl, y_belt_ctrl)
    sp_yt = CubicSpline(z_ctrl, y_top_ctrl)

    # Dense Z stations concentrated slightly near nose, tail, and wheel arches
    nz = 92
    s_lin = np.linspace(-1.0, 1.0, nz)
    # Smooth cosine-ish crowding near ends for round nose/tail
    zs = 2.36 * (0.72 * s_lin + 0.28 * np.sin(s_lin * math.pi * 0.5))

    # Cross-section loop around full perimeter (bottom-center -> right-sill -> right-belt -> top-center -> left-belt -> left-sill -> bottom-center)
    # Use 36 profile angles around cross section
    nu_sec = 40
    # Parameter t in [0, 1] around full closed cross-section:
    # 0.00..0.15: bottom right, 0.15..0.38: right flank, 0.38..0.50: right hood/deck to center
    # 0.50..0.62: center to left hood/deck, 0.62..0.85: left flank, 0.85..1.00: bottom left
    grid = np.zeros((nz, nu_sec, 3), dtype=np.float32)

    for i, z in enumerate(zs):
        wb = float(np.clip(sp_wb(z), 0.18, 0.95))
        wl = float(np.clip(sp_wl(z), 0.15, 0.93))
        yb = float(np.clip(sp_yb(z), 0.15, 0.45))
        ybl = float(np.clip(sp_ybl(z), 0.42, 1.08))
        yt = float(np.clip(sp_yt(z), ybl, 1.12))

        # Sculpt subtle fender flare & wheel arch cut-in around z = +-1.44m
        arch_lift = 0.0
        fender_flare = 0.0
        for z_ax in (-1.44, 1.44):
            dz = abs(z - z_ax)
            if dz < 0.40:
                t_a = dz / 0.40
                arch_lift = max(arch_lift, 0.38 * math.sqrt(max(0.0, 1.0 - t_a * t_a)))
            if dz < 0.58:
                fender_flare = max(fender_flare, 0.025 * math.cos(dz / 0.58 * math.pi * 0.5) ** 2)

        wb_e = wb + fender_flare
        wl_e = wl + fender_flare * 0.7

        # Taper ends smoothly to rounded nose/tail cap
        end_t = abs(z) / 2.36
        cap_round = math.sqrt(max(0.02, 1.0 - max(0.0, (end_t - 0.96) / 0.04) ** 2)) if end_t > 0.96 else 1.0

        # Build half-profile (right side, x <= 0) then mirror to left side (x >= 0)
        # 20 points from bottom-center -> right flank -> top-center
        half_n = nu_sec // 2
        pts_half = []
        for k in range(half_n):
            u = k / (half_n - 1)  # 0 = bottom-center, 1 = top-center
            if u < 0.22:
                # Flat underbody out to rocker
                t = u / 0.22
                x = -wl_e * 0.86 * t
                y = yb + (0.04 * (t ** 2))
            elif u < 0.68:
                # Sculpted lower-to-upper side flank with rounded bulge
                t = (u - 0.22) / 0.46  # 0 at rocker, 1 at shoulder crease
                bulge = math.sin(t * math.pi) * 0.045
                x = -(wl_e * (1.0 - t) + wb_e * t + bulge)
                y_sill = yb + 0.04
                y = y_sill + (ybl - y_sill) * (t ** 0.92)
                # Wheel arch cutout indent!
                if arch_lift > 0.01 and y < yb + 0.16 + arch_lift:
                    # Tuck wheel well inward smoothly so tires sit inside dark arch
                    well_blend = np.clip((yb + 0.16 + arch_lift - y) / 0.12, 0.0, 1.0)
                    x *= (1.0 - 0.22 * well_blend)
            else:
                # Shoulder over to hood/deck centerline
                t = (u - 0.68) / 0.32  # 0 at shoulder, 1 at center
                # Subtle Tesla fender-crest curve on hood
                x = -wb_e * math.cos(t * math.pi * 0.5)
                dome = math.sin(t * math.pi * 0.5) ** 0.85
                # Slight twin fender ridge on front hood
                hood_ridge = 0.018 * math.sin(t * math.pi) if (z > 0.95 and z < 2.15) else 0.0
                y = ybl + (yt - ybl) * dome + hood_ridge

            pts_half.append((x * cap_round, y))

        # Full closed cross-section: bottom-center -> right -> top-center -> left -> bottom-center
        full_pts = list(pts_half)
        for k in range(half_n - 2, -1, -1):
            px, py = pts_half[k]
            full_pts.append((-px, py))
        # Ensure exact nu_sec length
        while len(full_pts) < nu_sec:
            full_pts.append(pts_half[0])

        for j in range(nu_sec):
            grid[i, j, 0] = full_pts[j][0]
            grid[i, j, 1] = full_pts[j][1]
            grid[i, j, 2] = z

    body_main = _grid_to_mesh(grid, wrap_u=False, flip=True)

    # Close tiny front/rear nose/tail caps cleanly
    cap_parts = [body_main]
    for end_idx, flip_c in [(0, False), (nz - 1, True)]:
        ring = grid[end_idx]
        center = ring.mean(axis=0, keepdims=True)
        center[0, 2] += -0.025 if end_idx == 0 else 0.025
        v_cap = np.vstack([ring, center])
        c_idx = len(ring)
        f_cap = []
        for j in range(nu_sec):
            jn = (j + 1) % nu_sec
            f_cap.append((c_idx, jn, j) if flip_c else (c_idx, j, jn))
        cap_parts.append((v_cap, np.array(f_cap, dtype=np.uint32)))

    # =====================================================================
    # 2. SWEEPING FASTBACK GREENHOUSE (TINTED PANORAMIC GLASS + ROOF RAILS)
    # =====================================================================
    zg_ctrl = np.array([-1.98, -1.65, -1.15, -0.55, 0.05, 0.55, 0.95, 1.18])
    yg_top_ctrl = np.array([1.02, 1.17, 1.35, 1.445, 1.445, 1.35, 1.12, 0.93])
    yg_bot_ctrl = np.array([1.00, 1.00, 0.99, 0.97, 0.955, 0.94, 0.92, 0.91])
    wg_bot_ctrl = np.array([0.64, 0.78, 0.84, 0.85, 0.85, 0.84, 0.80, 0.70])
    wg_top_ctrl = np.array([0.52, 0.60, 0.63, 0.64, 0.64, 0.62, 0.60, 0.58])

    sp_ygt = CubicSpline(zg_ctrl, yg_top_ctrl)
    sp_ygb = CubicSpline(zg_ctrl, yg_bot_ctrl)
    sp_wgb = CubicSpline(zg_ctrl, wg_bot_ctrl)
    sp_wgt = CubicSpline(zg_ctrl, wg_top_ctrl)

    ngz = 48
    ngu = 28
    zgs = np.linspace(-1.98, 1.18, ngz)
    glass_grid = np.zeros((ngz, ngu, 3), dtype=np.float32)

    for i, z in enumerate(zgs):
        yt = float(sp_ygt(z))
        yb = float(sp_ygb(z))
        wb = float(sp_wgb(z))
        wt = float(sp_wgt(z))
        # Taper to meet hood/trunk cleanly at front/rear glass edges
        end_fade = 1.0
        if z > 1.08:
            end_fade = max(0.05, (1.18 - z) / 0.10)
        elif z < -1.88:
            end_fade = max(0.05, (z + 1.98) / 0.10)
        yt = yb + (yt - yb) * (end_fade ** 0.65)

        for j in range(ngu):
            # s from -1 (right belt) through 0 (roof center) to +1 (left belt)
            s = -1.0 + 2.0 * j / (ngu - 1)
            a = abs(s)
            sgn = -1.0 if s < 0 else 1.0
            if a < 0.55:
                # Panoramic glass roof dome
                t = a / 0.55
                x = sgn * wt * t
                y = yt - 0.032 * (t ** 2.2)
            else:
                # Tumblehome side windows curving down to beltline
                t = (a - 0.55) / 0.45  # 0 at roof rail, 1 at beltline
                x = sgn * (wt + (wb - wt) * (t ** 0.85) + 0.015 * math.sin(t * math.pi))
                y_rail = yt - 0.032
                y = y_rail - (y_rail - yb) * (t ** 1.15)
            glass_grid[i, j, 0] = x
            glass_grid[i, j, 1] = y
            glass_grid[i, j, 2] = z

    glass_mesh = _grid_to_mesh(glass_grid, wrap_u=False, flip=False)

    # Body-colored curved A/C-pillar roof rails framing the panoramic glass (left & right!)
    rail_parts = []
    for side in (-1.0, 1.0):
        n_r = 36
        z_rail = np.linspace(-1.90, 1.12, n_r)
        r_ring = 10
        r_grid = np.zeros((n_r, r_ring, 3), dtype=np.float32)
        for i, z in enumerate(z_rail):
            yt = float(sp_ygt(z)) - 0.028
            wt = float(sp_wgt(z)) + 0.008
            rad = 0.030 if (-1.35 < z < 0.70) else 0.024
            for j in range(r_ring):
                ang = 2.0 * math.pi * j / r_ring
                r_grid[i, j, 0] = side * wt + rad * math.cos(ang)
                r_grid[i, j, 1] = yt + rad * 0.72 * math.sin(ang)
                r_grid[i, j, 2] = z
        rail_parts.append(_grid_to_mesh(r_grid, wrap_u=False, flip=(side > 0)))

    # =====================================================================
    # 3. SIDE MIRRORS (Body cap + Black lower stalk)
    # =====================================================================
    mirror_body_parts = []
    mirror_trim_parts = []
    for side in (-1.0, 1.0):
        # Upper Pearl White aerodynamic mirror housing
        mirror_body_parts.append(_make_ellipsoid(side * 1.01, 0.99, 0.56, 0.11, 0.055, 0.075, nu=14, nv=10))
        # Dark lower mirror stalk + base
        mirror_trim_parts.append(_make_box(side * 0.91, 0.955, 0.59, 0.16, 0.038, 0.065, rot_y=side * 0.25))

    # =====================================================================
    # 4. BLACK TRIM: B-pillars, flush door handles, rear diffuser, front lower lip, wheel well liners
    # =====================================================================
    trim_parts = list(mirror_trim_parts)
    # Rear lower aerodynamic diffuser (tucked flush under bumper)
    trim_parts.append(_make_box(0.0, 0.30, -2.26, 1.18, 0.14, 0.12))
    # Front lower subtle splitter intake
    trim_parts.append(_make_box(0.0, 0.24, 2.30, 1.20, 0.10, 0.14))
    # Flush black door handles + side fender repeater camera pods
    for side in (-1.0, 1.0):
        # Front & rear flush door handles
        trim_parts.append(_make_box(side * 0.915, 0.84, 0.12, 0.025, 0.028, 0.17))
        trim_parts.append(_make_box(side * 0.915, 0.85, -0.78, 0.025, 0.028, 0.17))
        # Side repeater camera pod (where Tesla's real repeater cameras live!)
        trim_parts.append(_make_box(side * 0.925, 0.78, 0.92, 0.035, 0.045, 0.14))
    # Dark inner wheel well cylinders so wheel arches look deep and solid
    for side in (-1.0, 1.0):
        for z_ax in (-1.44, 1.44):
            trim_parts.append(_make_ellipsoid(side * 0.74, 0.36, z_ax, 0.16, 0.38, 0.40, nu=14, nv=10))

    # =====================================================================
    # 5. LED HEADLIGHTS, TAILLIGHTS/BRAKE LIGHTS, LEFT & RIGHT TURN SIGNALS
    # =====================================================================
    headlight_parts = []
    taillight_parts = []
    blinker_l_parts = []
    blinker_r_parts = []

    for side in (-1.0, 1.0):
        # Sleek swept Tesla Highland-style LED Headlights
        headlight_parts.append(_make_box(side * 0.65, 0.66, 2.13, 0.34, 0.055, 0.22, rot_y=-side * 0.48, rot_x=0.18))
        # Sculpted C-shape Rear Taillights / Brake lights
        taillight_parts.append(_make_box(side * 0.66, 0.88, -2.23, 0.38, 0.068, 0.16, rot_y=side * 0.35))
        taillight_parts.append(_make_box(side * 0.81, 0.84, -2.14, 0.10, 0.11, 0.18, rot_y=side * 0.55))

    # Center High-Mounted Stop Lamp (CHMSL) under rear glass lip
    taillight_parts.append(_make_box(0.0, 1.05, -1.94, 0.44, 0.025, 0.05))

    # Left turn signal strips (front DRL corner + side repeater pod + rear outer strip)
    blinker_l_parts.append(_make_box(0.76, 0.64, 2.04, 0.16, 0.035, 0.14, rot_y=-0.52))
    blinker_l_parts.append(_make_box(0.94, 0.78, 0.92, 0.025, 0.025, 0.11))
    blinker_l_parts.append(_make_box(0.74, 0.81, -2.20, 0.22, 0.036, 0.12, rot_y=0.38))

    # Right turn signal strips (mirrored)
    blinker_r_parts.append(_make_box(-0.76, 0.64, 2.04, 0.16, 0.035, 0.14, rot_y=0.52))
    blinker_r_parts.append(_make_box(-0.94, 0.78, 0.92, 0.025, 0.025, 0.11))
    blinker_r_parts.append(_make_box(-0.74, 0.81, -2.20, 0.22, 0.036, 0.12, rot_y=-0.38))

    # Rear green Chinese EV license plate accent (flush on rear bumper)
    plate_parts = [_make_box(0.0, 0.56, -2.365, 0.48, 0.14, 0.024)]

    return {
        "body": _merge_parts(cap_parts + rail_parts + mirror_body_parts),
        "glass": _merge_parts([glass_mesh]),
        "trim": _merge_parts(trim_parts),
        "headlights": _merge_parts(headlight_parts),
        "taillights": _merge_parts(taillight_parts),
        "blinker_l": _merge_parts(blinker_l_parts),
        "blinker_r": _merge_parts(blinker_r_parts),
        "plate": _merge_parts(plate_parts),
    }


def _build_wheel_mesh(side_sign: float) -> Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """
    Build one detailed Tesla 19"/20" Überturbine wheel in local hub coordinates:
      center = (0, 0, 0), rotation axis = X, outer face at x = side_sign * (w/2).
    """
    r_outer = 0.345
    r_rim = 0.245
    half_w = 0.122
    n_ang = 32
    n_prof = 18

    # 1. Tire torus profile around radial cross section
    # Profile angles around tire section: outer sidewall -> tread -> inner sidewall -> bead
    prof_pts = []
    for j in range(n_prof):
        t = j / (n_prof - 1)  # 0..1 around tire cross-section
        ang = t * 2.0 * math.pi
        # Superellipse-like tire cross-section
        ca, sa = math.cos(ang), math.sin(ang)
        sx = math.copysign(abs(ca) ** 0.65, ca) * half_w
        sr = (r_rim + r_outer) * 0.5 + math.copysign(abs(sa) ** 0.72, sa) * ((r_outer - r_rim) * 0.5)
        prof_pts.append((sx, sr))

    tire_grid = np.zeros((n_ang, n_prof, 3), dtype=np.float32)
    for i in range(n_ang):
        th = 2.0 * math.pi * i / n_ang
        ct, st = math.cos(th), math.sin(th)
        for j, (sx, sr) in enumerate(prof_pts):
            tire_grid[i, j, 0] = sx
            tire_grid[i, j, 1] = sr * ct
            tire_grid[i, j, 2] = sr * st
    tire_mesh = _grid_to_mesh(tire_grid, wrap_u=True, flip=False)

    # 2. Gunmetal Alloy Rim barrel + 10 angled turbine spokes + center hub cap
    rim_parts = []
    # Rim outer lip ring
    lip_grid = np.zeros((n_ang, 6, 3), dtype=np.float32)
    lip_prof = [
        (side_sign * half_w * 0.92, r_rim + 0.008),
        (side_sign * half_w * 0.96, r_rim - 0.015),
        (side_sign * half_w * 0.60, r_rim - 0.022),
        (-side_sign * half_w * 0.70, r_rim - 0.022),
        (-side_sign * half_w * 0.85, r_rim),
        (side_sign * half_w * 0.92, r_rim + 0.008),
    ]
    for i in range(n_ang):
        th = 2.0 * math.pi * i / n_ang
        ct, st = math.cos(th), math.sin(th)
        for j, (sx, sr) in enumerate(lip_prof):
            lip_grid[i, j, 0] = sx
            lip_grid[i, j, 1] = sr * ct
            lip_grid[i, j, 2] = sr * st
    rim_parts.append(_grid_to_mesh(lip_grid, wrap_u=True, flip=(side_sign < 0)))

    # Center aero cap
    rim_parts.append(_make_ellipsoid(side_sign * half_w * 0.78, 0.0, 0.0, 0.032, 0.062, 0.062, nu=14, nv=8))

    # 10 turbine spokes radiating from center to rim
    n_spokes = 10
    for k in range(n_spokes):
        th = 2.0 * math.pi * k / n_spokes
        cy = 0.135 * math.cos(th)
        cz = 0.135 * math.sin(th)
        # Spoke bar rotated around X by th
        v_s, f_s = _make_box(0.0, 0.0, 0.0, 0.026, 0.185, 0.028)
        # Slight turbine twist
        c, s = math.cos(th + 0.18), math.sin(th + 0.18)
        y0, z0 = v_s[:, 1].copy(), v_s[:, 2].copy()
        v_s[:, 1] = c * y0 - s * z0 + cy
        v_s[:, 2] = s * y0 + c * z0 + cz
        v_s[:, 0] += side_sign * (half_w * 0.75)
        rim_parts.append((v_s, f_s))

    # Inner brake disc + performance caliper accent
    caliper_parts = [_make_box(side_sign * half_w * 0.38, 0.02, -0.13, 0.055, 0.11, 0.065)]

    return {
        "tire": _merge_parts([tire_mesh]),
        "rim": _merge_parts(rim_parts),
        "caliper": _merge_parts(caliper_parts),
    }


def _merge_faceted(part_list: List[Tuple[np.ndarray, np.ndarray]]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Merge faceted meshes keeping razor-sharp per-triangle flat normals (essential for Cybertruck!)."""
    all_v, all_n, all_f = [], [], []
    offset = 0
    for v, f in part_list:
        if len(v) == 0 or len(f) == 0:
            continue
        v32 = np.asarray(v, dtype=np.float32)
        f32 = np.asarray(f, dtype=np.uint32)
        p0, p1, p2 = v32[f32[:, 0]], v32[f32[:, 1]], v32[f32[:, 2]]
        fn = np.cross(p1 - p0, p2 - p0)
        fn = fn / np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-8)
        nv_flat = np.empty((len(f32) * 3, 3), dtype=np.float32)
        nn_flat = np.empty((len(f32) * 3, 3), dtype=np.float32)
        nv_flat[0::3], nv_flat[1::3], nv_flat[2::3] = p0, p1, p2
        nn_flat[0::3], nn_flat[1::3], nn_flat[2::3] = fn, fn, fn
        nf_flat = np.arange(offset, offset + len(f32) * 3, dtype=np.uint32).reshape(-1, 3)
        all_v.append(nv_flat)
        all_n.append(nn_flat)
        all_f.append(nf_flat)
        offset += len(f32) * 3
    if not all_v:
        return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.float32), np.zeros((0, 3), np.uint32)
    return np.vstack(all_v), np.vstack(all_n), np.vstack(all_f)


def build_cybertruck_static_parts() -> Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """
    Build iconic Tesla Cybertruck origami-faceted stainless exoskeleton in the exact same
    Y-up (+Z forward, +X left) local coordinates & wheelbase (`z = +-1.44m`) so existing
    steering/spinning wheel rigs swap cleanly at 0ms!
    """
    def _quad_part(q0, q1, q2, q3):
        v = np.array([q0, q1, q2, q3], dtype=np.float32)
        f = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.uint32)
        return v, f

    # Key longitudinal profile stations: (z, w_bot, y_bot, w_belt, y_belt, w_top, y_top)
    # Rear tailgate (-2.48) -> Bed/C-pillar (-1.40) -> Roof Apex (+0.12) -> Base of windshield (+1.48) -> Frunk nose (+2.46)
    st = [
        (-2.48, 0.90, 0.42, 0.97, 1.24, 0.78, 1.28),  # 0: Rear tailgate
        (-1.42, 0.94, 0.34, 0.99, 1.22, 0.76, 1.48),  # 1: Mid tonneau vault
        ( 0.12, 0.95, 0.34, 0.99, 1.18, 0.70, 1.78),  # 2: Iconic sharp triangular roof apex!
        ( 1.52, 0.94, 0.34, 0.98, 1.04, 0.76, 1.12),  # 3: Base of raked windshield / frunk crease
        ( 2.46, 0.84, 0.42, 0.92, 0.96, 0.82, 0.98),  # 4: Front stainless nose
    ]

    body_parts = []
    glass_parts = []
    trim_parts = []

    for i in range(len(st) - 1):
        z0, wb0, yb0, wbl0, ybl0, wt0, yt0 = st[i]
        z1, wb1, yb1, wbl1, ybl1, wt1, yt1 = st[i + 1]
        for sgn in (+1.0, -1.0):
            # Lower flat stainless doors / fenders (beltline to rocker)
            p_b0 = (sgn * wb0, yb0, z0);   p_b1 = (sgn * wb1, yb1, z1)
            p_m0 = (sgn * wbl0, ybl0, z0); p_m1 = (sgn * wbl1, ybl1, z1)
            p_t0 = (sgn * wt0, yt0, z0);   p_t1 = (sgn * wt1, yt1, z1)
            if sgn > 0:
                body_parts.append(_quad_part(p_b0, p_b1, p_m1, p_m0))
            else:
                body_parts.append(_quad_part(p_b1, p_b0, p_m0, p_m1))

            # Upper sail-pillar / side windows: i==1 (rear cabin window) & i==2 (front cabin window)
            if i in (1, 2):
                # Stainless sail/A-pillar frame + inset dark armored side glass
                if sgn > 0:
                    glass_parts.append(_quad_part(p_m0, p_m1, p_t1, p_t0))
                else:
                    glass_parts.append(_quad_part(p_m1, p_m0, p_t0, p_t1))
            else:
                if sgn > 0:
                    body_parts.append(_quad_part(p_m0, p_m1, p_t1, p_t0))
                else:
                    body_parts.append(_quad_part(p_m1, p_m0, p_t0, p_t1))

        # Top surface: i==0,1 = dark ribbed vault tonneau cover; i==2 = giant flat windshield glass; i==3 = stainless frunk hood
        tl0, tr0 = (wt0, yt0, z0), (-wt0, yt0, z0)
        tl1, tr1 = (wt1, yt1, z1), (-wt1, yt1, z1)
        if i == 2:
            glass_parts.append(_quad_part(tr0, tl0, tl1, tr1))
        elif i in (0, 1):
            trim_parts.append(_quad_part(tr0, tl0, tl1, tr1))
        else:
            body_parts.append(_quad_part(tr0, tl0, tl1, tr1))

        # Flat underbody pan
        bl0, br0 = (wb0, yb0, z0), (-wb0, yb0, z0)
        bl1, br1 = (wb1, yb1, z1), (-wb1, yb1, z1)
        trim_parts.append(_quad_part(bl0, br0, br1, bl1))

    # Rear tailgate flat vertical stainless slab + Front flat nose fascia
    z0, wb0, yb0, wbl0, ybl0, wt0, yt0 = st[0]
    body_parts.append(_quad_part((wb0, yb0, z0), (-wb0, yb0, z0), (-wbl0, ybl0, z0), (wbl0, ybl0, z0)))
    body_parts.append(_quad_part((wbl0, ybl0, z0), (-wbl0, ybl0, z0), (-wt0, yt0, z0), (wt0, yt0, z0)))
    zf, wbf, ybf, wblf, yblf, wtf, ytf = st[-1]
    body_parts.append(_quad_part((-wbf, ybf, zf), (wbf, ybf, zf), (wblf, yblf, zf), (-wblf, yblf, zf)))

    # Matte black rugged bumpers, trapezoidal wheel-arch overfenders, angular mirrors & wheel wells
    trim_parts.append(_make_box(0.0, 0.35, 2.48, 1.84, 0.24, 0.16))   # Front bumper
    trim_parts.append(_make_box(0.0, 0.36, -2.50, 1.86, 0.26, 0.16))  # Rear bumper
    for sgn in (+1.0, -1.0):
        trim_parts.append(_make_box(sgn * 1.04, 1.08, 0.96, 0.14, 0.10, 0.16, rot_y=-sgn * 0.28))  # Angular mirror
        for z_ax in (-1.44, 1.44):
            trim_parts.append(_make_box(sgn * 0.98, 0.72, z_ax, 0.08, 0.14, 0.86))                # Flat fender flare top
            trim_parts.append(_make_box(sgn * 0.98, 0.54, z_ax + 0.44, 0.08, 0.34, 0.12, rot_x=0.35))
            trim_parts.append(_make_box(sgn * 0.98, 0.54, z_ax - 0.44, 0.08, 0.34, 0.12, rot_x=-0.35))
            trim_parts.append(_make_ellipsoid(sgn * 0.76, 0.38, z_ax, 0.18, 0.40, 0.42, nu=12, nv=8))

    # Signature full-width front white LED light bar & full-width rear crimson light bar!
    headlight_parts = [_make_box(0.0, 0.94, 2.475, 1.82, 0.055, 0.045)]
    taillight_parts = [_make_box(0.0, 1.21, -2.495, 1.88, 0.068, 0.045)]
    blinker_l_parts = [_make_box(0.84, 0.82, 2.46, 0.22, 0.045, 0.05), _make_box(0.86, 1.12, -2.49, 0.22, 0.05, 0.04)]
    blinker_r_parts = [_make_box(-0.84, 0.82, 2.46, 0.22, 0.045, 0.05), _make_box(-0.86, 1.12, -2.49, 0.22, 0.05, 0.04)]
    plate_parts = [_make_box(0.0, 0.68, -2.505, 0.48, 0.14, 0.025)]

    return {
        "body": _merge_faceted(body_parts),
        "glass": _merge_faceted(glass_parts),
        "trim": _merge_faceted(trim_parts),
        "headlights": _merge_faceted(headlight_parts),
        "taillights": _merge_faceted(taillight_parts),
        "blinker_l": _merge_faceted(blinker_l_parts),
        "blinker_r": _merge_faceted(blinker_r_parts),
        "plate": _merge_faceted(plate_parts),
    }


def build_tesla_model() -> dict:
    """
    Build the complete articulated 3D Tesla model dictionary:
      - static_parts: dict[part_name -> (verts, normals, faces)]
      - cybertruck_parts: dict[part_name -> (verts, normals, faces)]
      - wheel_positions: dict[wheel_name -> (x, y, z, side_sign, is_front)]
      - wheel_meshes: {'left': ..., 'right': ...}
    """
    static_parts = _build_lower_body_and_cabin()
    cybertruck_parts = build_cybertruck_static_parts()
    wheel_left = _build_wheel_mesh(+1.0)
    wheel_right = _build_wheel_mesh(-1.0)

    wheel_positions = {
        "wheel_fl": (0.81, 0.345, 1.44, +1.0, True),
        "wheel_fr": (-0.81, 0.345, 1.44, -1.0, True),
        "wheel_rl": (0.81, 0.345, -1.44, +1.0, False),
        "wheel_rr": (-0.81, 0.345, -1.44, -1.0, False),
    }
    return {
        "static_parts": static_parts,
        "cybertruck_parts": cybertruck_parts,
        "wheel_positions": wheel_positions,
        "wheel_meshes": {"left": wheel_left, "right": wheel_right},
    }


def export_tesla_json(out_path: str):
    """Export the 3D Tesla mesh as compact JSON so the Three.js browser viewer shares the exact model."""
    model = build_tesla_model()

    def pack(vnf):
        v, n, f = vnf
        return {
            "v": np.round(v.ravel(), 4).tolist(),
            "n": np.round(n.ravel(), 3).tolist(),
            "f": f.ravel().tolist(),
        }

    payload = {
        "static_parts": {k: pack(vnf) for k, vnf in model["static_parts"].items()},
        "wheel_positions": {k: list(v) for k, v in model["wheel_positions"].items()},
        "wheel_meshes": {
            side: {k: pack(vnf) for k, vnf in parts.items()}
            for side, parts in model["wheel_meshes"].items()
        },
    }
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fp:
        json.dump(payload, fp, separators=(",", ":"))
    print(f"Exported 3D Tesla mesh JSON -> {out_path} ({os.path.getsize(out_path)/1024:.1f} KB)")


if __name__ == "__main__":
    m = build_tesla_model()
    total_tris = sum(len(f) for _, _, f in m["static_parts"].values())
    wheel_tris = sum(len(f) for _, _, f in m["wheel_meshes"]["left"].values()) * 4
    print(f"3D Tesla model built: {total_tris} body/detail tris + {wheel_tris} wheel tris = {total_tris + wheel_tris} total tris")
    _root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    export_tesla_json(os.path.join(_root, "web", "tesla_model.json"))
