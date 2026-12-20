"""
Procedural Tesla FSD 15 Style 3D World Asset Library.

Generates clean, architectural, Tesla-minimalist 3D meshes (in Y-up meters, +Z forward)
for all traffic participants and roadside world-map elements:
  - sedan (body, glass, wheels, taillights)
  - suv (body, glass, wheels, taillights)
  - truck (body, glass, wheels, taillights)
  - bus (body, glass, wheels, taillights)
  - rider (scooter/e-bike + cyclist/motorcyclist silhouette)
  - pedestrian (minimalist sculpted human figure)
  - cone (iconic Tesla orange traffic cone + white collar)
  - traffic_light (cantilever pole + 3-lens signal head)
  - tree (architectural minimalist multi-crown tree)
  - streetlight (slender modern lamp pole)
  - building (chamfered architectural 3D city block)
"""

import math
from typing import Dict, List, Tuple
import numpy as np

from tesla_model import _compute_smooth_normals, _grid_to_mesh, _make_box, _make_ellipsoid, _merge_parts


def _make_cylinder(cx, cy_bot, cz, r_bot, r_top, height, n_seg=18) -> Tuple[np.ndarray, np.ndarray]:
    """Vertical frustum/cylinder along +Y from cy_bot to cy_bot + height."""
    angs = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False)
    grid = np.zeros((n_seg, 4, 3), dtype=np.float32)
    for i, a in enumerate(angs):
        ca, sa = math.cos(a), math.sin(a)
        grid[i, 0] = (cx, cy_bot, cz)
        grid[i, 1] = (cx + r_bot * ca, cy_bot, cz + r_bot * sa)
        grid[i, 2] = (cx + r_top * ca, cy_bot + height, cz + r_top * sa)
        grid[i, 3] = (cx, cy_bot + height, cz)
    return _grid_to_mesh(grid, wrap_u=True, flip=False)


def _make_wheel_cyl(cx, cy, cz, radius=0.33, width=0.22, n_seg=16) -> Tuple[np.ndarray, np.ndarray]:
    """Wheel cylinder with axis along X."""
    angs = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False)
    hw = width * 0.5
    grid = np.zeros((n_seg, 4, 3), dtype=np.float32)
    for i, a in enumerate(angs):
        ca, sa = math.cos(a), math.sin(a)
        grid[i, 0] = (cx - hw, cy, cz)
        grid[i, 1] = (cx - hw, cy + radius * ca, cz + radius * sa)
        grid[i, 2] = (cx + hw, cy + radius * ca, cz + radius * sa)
        grid[i, 3] = (cx + hw, cy, cz)
    return _grid_to_mesh(grid, wrap_u=True, flip=False)


def _make_sculpted_vehicle(length, width, body_h, cabin_h, cabin_z0, cabin_z1, hood_slope=0.14, r_wheel=0.33, is_suv=False):
    """Build a smooth chamfered Tesla-FSD-style stylized 3D vehicle (body, glass, wheels, taillights)."""
    hw = width * 0.5
    hl = length * 0.5
    y0 = 0.18

    # Lower body loft along Z
    zs = np.array([-hl, -hl * 0.94, -hl * 0.72, 0.0, hl * 0.65, hl * 0.90, hl])
    ws = np.array([hw * 0.72, hw * 0.95, hw, hw, hw, hw * 0.92, hw * 0.68])
    y_tops = np.array([body_h * 0.88, body_h * 0.98, body_h, body_h * 0.96, body_h * 0.92, body_h - hood_slope, body_h * 0.62])
    y_bots = np.array([y0 + 0.12, y0 + 0.03, y0, y0, y0, y0 + 0.03, y0 + 0.10])

    n_sec = 16
    grid = np.zeros((len(zs), n_sec, 3), dtype=np.float32)
    for i in range(len(zs)):
        z, w, yt, yb = zs[i], ws[i], y_tops[i], y_bots[i]
        ym = yb + (yt - yb) * 0.72
        prof = [
            (0.0, yb), (-w * 0.85, yb), (-w, yb + 0.08), (-w, ym), (-w * 0.90, yt), (-w * 0.45, yt + 0.025),
            (0.0, yt + 0.03),
            (w * 0.45, yt + 0.025), (w * 0.90, yt), (w, ym), (w, yb + 0.08), (w * 0.85, yb),
            (0.0, yb), (0.0, yb), (0.0, yb), (0.0, yb),
        ]
        # Clean 12-pt closed profile interpolated to n_sec
        pts12 = [
            (0.0, yb), (-w * 0.82, yb), (-w, yb + 0.08), (-w, ym), (-w * 0.88, yt), (-w * 0.42, yt + 0.025),
            (0.0, yt + 0.03),
            (w * 0.42, yt + 0.025), (w * 0.88, yt), (w, ym), (w, yb + 0.08), (w * 0.82, yb),
        ]
        for j in range(n_sec):
            t = j / (n_sec - 1) * (len(pts12) - 1)
            k0 = int(t)
            k1 = min(k0 + 1, len(pts12) - 1)
            ft = t - k0
            px = pts12[k0][0] * (1 - ft) + pts12[k1][0] * ft
            py = pts12[k0][1] * (1 - ft) + pts12[k1][1] * ft
            grid[i, j] = (px, py, z)

    body_parts = [_grid_to_mesh(grid, wrap_u=False, flip=True)]
    # Cap ends
    for idx, flip_c in [(0, False), (len(zs) - 1, True)]:
        ring = grid[idx]
        c = ring.mean(axis=0, keepdims=True)
        v_c = np.vstack([ring, c])
        ci = len(ring)
        f_c = [(ci, (j + 1) % n_sec, j) if flip_c else (ci, j, (j + 1) % n_sec) for j in range(n_sec)]
        body_parts.append((v_c, np.array(f_c, dtype=np.uint32)))

    # Cabin greenhouse (dark frosted glass)
    zc = np.array([cabin_z0, cabin_z0 + 0.35 if not is_suv else cabin_z0 + 0.18, (cabin_z0 + cabin_z1) * 0.5, cabin_z1 - 0.42, cabin_z1])
    wb_c = hw * 0.86
    wt_c = hw * 0.66
    y_cb = body_h * 0.94
    y_ct_arr = np.array([y_cb + 0.02, cabin_h * 0.97, cabin_h, cabin_h * 0.95, y_cb + 0.01])
    w_top_arr = np.array([wb_c * 0.86, wt_c, wt_c, wt_c * 0.96, wb_c * 0.84])
    g_grid = np.zeros((len(zc), 10, 3), dtype=np.float32)
    for i in range(len(zc)):
        z, yt, wt = zc[i], y_ct_arr[i], w_top_arr[i]
        pts = [
            (-wb_c, y_cb), (-wb_c * 0.94, (y_cb + yt) * 0.5), (-wt, yt - 0.02), (-wt * 0.5, yt),
            (0.0, yt + 0.01),
            (wt * 0.5, yt), (wt, yt - 0.02), (wb_c * 0.94, (y_cb + yt) * 0.5), (wb_c, y_cb),
            (0.0, y_cb),
        ]
        for j in range(10):
            g_grid[i, j] = (pts[j][0], pts[j][1], z)
    glass_mesh = _grid_to_mesh(g_grid, wrap_u=False, flip=False)

    # Roof cap on cabin (body-colored sleek roof panel for SUV/sedan)
    roof_box = _make_box(0.0, cabin_h - 0.01, (zc[1] + zc[3]) * 0.5, wt_c * 1.85, 0.04, zc[3] - zc[1])
    body_parts.append(roof_box)

    # 4 Wheels
    wb_z = length * 0.30
    wheels = []
    for sx in (-1.0, 1.0):
        for sz in (-wb_z, wb_z):
            wheels.append(_make_wheel_cyl(sx * (hw - 0.08), r_wheel, sz, radius=r_wheel, width=0.23))

    # Rear taillight strip
    tails = [
        _make_box(hw * 0.58, body_h * 0.82, -hl + 0.04, width * 0.24, 0.08, 0.08),
        _make_box(-hw * 0.58, body_h * 0.82, -hl + 0.04, width * 0.24, 0.08, 0.08),
    ]

    return {
        "body": _merge_parts(body_parts),
        "glass": _merge_parts([glass_mesh]),
        "wheels": _merge_parts(wheels),
        "taillights": _merge_parts(tails),
    }


def _build_truck():
    body = [
        # Cargo box
        _make_box(0.0, 1.85, -0.75, 2.30, 2.25, 4.70),
        # Cab
        _make_box(0.0, 1.38, 2.45, 2.18, 1.85, 1.65),
        # Lower chassis bumper
        _make_box(0.0, 0.55, 0.40, 2.15, 0.38, 6.20),
    ]
    glass = [
        _make_box(0.0, 1.82, 3.24, 1.98, 0.72, 0.12),
        _make_box(0.0, 1.82, 2.60, 2.22, 0.68, 1.10),
    ]
    wheels = [
        _make_wheel_cyl(1.06, 0.45, 2.35, 0.45, 0.28),
        _make_wheel_cyl(-1.06, 0.45, 2.35, 0.45, 0.28),
        _make_wheel_cyl(1.06, 0.45, -1.55, 0.45, 0.34),
        _make_wheel_cyl(-1.06, 0.45, -1.55, 0.45, 0.34),
        _make_wheel_cyl(1.06, 0.45, -2.55, 0.45, 0.34),
        _make_wheel_cyl(-1.06, 0.45, -2.55, 0.45, 0.34),
    ]
    tails = [
        _make_box(0.88, 0.82, -3.12, 0.36, 0.14, 0.08),
        _make_box(-0.88, 0.82, -3.12, 0.36, 0.14, 0.08),
    ]
    return {
        "body": _merge_parts(body),
        "glass": _merge_parts(glass),
        "wheels": _merge_parts(wheels),
        "taillights": _merge_parts(tails),
    }


def _build_bus():
    body = [_make_box(0.0, 1.72, 0.0, 2.48, 2.68, 9.6)]
    glass = [
        _make_box(0.0, 2.02, 4.78, 2.30, 1.20, 0.12),
        _make_box(0.0, 2.05, 0.20, 2.52, 1.15, 8.60),
    ]
    wheels = [
        _make_wheel_cyl(1.16, 0.46, 3.0, 0.46, 0.30),
        _make_wheel_cyl(-1.16, 0.46, 3.0, 0.46, 0.30),
        _make_wheel_cyl(1.16, 0.46, -2.8, 0.46, 0.32),
        _make_wheel_cyl(-1.16, 0.46, -2.8, 0.46, 0.32),
    ]
    tails = [
        _make_box(0.95, 0.95, -4.82, 0.32, 0.20, 0.08),
        _make_box(-0.95, 0.95, -4.82, 0.32, 0.20, 0.08),
    ]
    return {
        "body": _merge_parts(body),
        "glass": _merge_parts(glass),
        "wheels": _merge_parts(wheels),
        "taillights": _merge_parts(tails),
    }


def _build_rider():
    """Minimalist sculpted e-bike / motorcycle + rider (very common on Beijing streets!)."""
    body = [
        # Scooter/bike body
        _make_box(0.0, 0.62, 0.05, 0.34, 0.42, 1.25),
        _make_box(0.0, 0.98, 0.52, 0.56, 0.07, 0.10),  # handlebar
        # Rider torso + shoulders + helmeted head
        _make_ellipsoid(0.0, 1.16, -0.10, 0.21, 0.30, 0.17, nu=12, nv=10),
        _make_ellipsoid(0.0, 1.56, -0.05, 0.13, 0.14, 0.14, nu=12, nv=10),
    ]
    wheels = [
        _make_wheel_cyl(0.0, 0.28, 0.62, 0.28, 0.10, n_seg=14),
        _make_wheel_cyl(0.0, 0.28, -0.60, 0.28, 0.10, n_seg=14),
    ]
    tails = [_make_box(0.0, 0.68, -0.65, 0.12, 0.08, 0.06)]
    return {
        "body": _merge_parts(body),
        "wheels": _merge_parts(wheels),
        "taillights": _merge_parts(tails),
    }


def _build_pedestrian():
    """Minimalist architectural Tesla FSD human figure."""
    parts = [
        _make_ellipsoid(0.0, 1.58, 0.0, 0.105, 0.12, 0.11, nu=12, nv=10),  # head
        _make_ellipsoid(0.0, 1.15, 0.0, 0.20, 0.30, 0.12, nu=12, nv=10),   # torso
        _make_cylinder(0.08, 0.0, 0.05, 0.055, 0.068, 0.86, n_seg=10),     # left leg
        _make_cylinder(-0.08, 0.0, -0.05, 0.055, 0.068, 0.86, n_seg=10),   # right leg
    ]
    return {"body": _merge_parts(parts)}


def _build_cone():
    """Iconic Tesla FSD bright orange traffic cone with white reflective collar."""
    orange_parts = [
        _make_box(0.0, 0.03, 0.0, 0.38, 0.06, 0.38),
        _make_cylinder(0.0, 0.05, 0.0, 0.14, 0.035, 0.68, n_seg=14),
    ]
    collar = [_make_cylinder(0.0, 0.36, 0.0, 0.095, 0.072, 0.15, n_seg=14)]
    return {"orange": _merge_parts(orange_parts), "white": _merge_parts(collar)}


def _build_tree():
    """Minimalist Apple-Maps / Tesla-FSD architectural 3D street tree."""
    trunk = [_make_cylinder(0.0, 0.0, 0.0, 0.13, 0.085, 2.5, n_seg=10)]
    crown = [
        _make_ellipsoid(0.0, 3.65, 0.0, 1.45, 1.55, 1.45, nu=14, nv=10),
        _make_ellipsoid(0.65, 3.15, 0.45, 0.95, 1.00, 0.95, nu=12, nv=8),
        _make_ellipsoid(-0.55, 3.30, -0.45, 1.00, 1.05, 1.00, nu=12, nv=8),
    ]
    return {"trunk": _merge_parts(trunk), "crown": _merge_parts(crown)}


def _build_streetlight():
    """Minimalist modern urban street lamp post."""
    pole = [
        _make_cylinder(0.0, 0.0, 0.0, 0.09, 0.055, 6.2, n_seg=10),
        _make_box(0.75, 6.15, 0.0, 1.65, 0.08, 0.10),
    ]
    lamp = [_make_box(1.45, 6.08, 0.0, 0.45, 0.06, 0.18)]
    return {"pole": _merge_parts(pole), "lamp": _merge_parts(lamp)}


def _build_traffic_light():
    """3D roadside traffic signal pole + 3-aspect light box."""
    pole = [
        _make_cylinder(0.0, 0.0, 0.0, 0.10, 0.075, 5.8, n_seg=10),
        _make_box(0.0, 5.75, 0.0, 0.12, 0.12, 0.12),
    ]
    housing = [_make_box(0.0, 5.40, 0.0, 0.36, 0.95, 0.28)]
    lens_r = [_make_ellipsoid(0.0, 5.68, -0.14, 0.10, 0.10, 0.04, nu=12, nv=8)]
    lens_y = [_make_ellipsoid(0.0, 5.40, -0.14, 0.10, 0.10, 0.04, nu=12, nv=8)]
    lens_g = [_make_ellipsoid(0.0, 5.12, -0.14, 0.10, 0.10, 0.04, nu=12, nv=8)]
    return {
        "pole": _merge_parts(pole),
        "housing": _merge_parts(housing),
        "red": _merge_parts(lens_r),
        "yellow": _merge_parts(lens_y),
        "green": _merge_parts(lens_g),
    }


def _build_unit_building():
    """Unit architectural 3D city block (base y=0..1, x=-0.5..0.5, z=-0.5..0.5) with sleek roof parapet."""
    parts = [
        _make_box(0.0, 0.49, 0.0, 1.0, 0.98, 1.0),
        _make_box(0.0, 0.99, 0.0, 0.94, 0.02, 0.94),
    ]
    return {"block": _merge_parts(parts)}


def build_all_fsd_assets() -> Dict[str, Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]]]:
    return {
        "sedan": _make_sculpted_vehicle(4.62, 1.84, 0.92, 1.44, -1.65, 1.05, hood_slope=0.18, r_wheel=0.33, is_suv=False),
        "suv":   _make_sculpted_vehicle(4.78, 1.94, 1.05, 1.70, -1.95, 1.05, hood_slope=0.14, r_wheel=0.37, is_suv=True),
        "truck": _build_truck(),
        "bus":   _build_bus(),
        "rider": _build_rider(),
        "pedestrian": _build_pedestrian(),
        "cone":  _build_cone(),
        "tree":  _build_tree(),
        "streetlight": _build_streetlight(),
        "traffic_light": _build_traffic_light(),
        "building": _build_unit_building(),
    }


if __name__ == "__main__":
    assets = build_all_fsd_assets()
    for name, parts in assets.items():
        tris = sum(len(f) for _, _, f in parts.values())
        print(f"  {name:15s}: {tris:5d} tris ({list(parts.keys())})")
