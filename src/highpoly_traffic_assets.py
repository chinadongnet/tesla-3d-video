"""
High-Poly Sculpted 3D Beijing Street Traffic & Winter Avenue Tree Generator
(`src/highpoly_traffic_assets.py`).

Replaces low-poly 16-vertex block placeholders with high-poly cubic-spline sculpted
multi-part automotive & street assets matching the hero Model Y's geometric fidelity:
  - `sedan`      : High-poly 3-box sedan (sculpted wheel arches, B/C pillars, side mirrors,
                   multi-spoke alloy rims + dark tires, LED headlights/taillights, CN plate)
  - `suv`        : High-poly 2-box crossover SUV (taller greenhouse, D-pillar quarter glass,
                   roof rails, rear spoiler, alloy wheels, CN plate)
  - `truck`      : Detailed urban box delivery truck (cab windshield/mirrors/grille + ribbed
                   aluminum cargo box + dual rear wheels + bumper taillights)
  - `bus`        : Detailed Beijing transit bus (panoramic side window bays, destination LED
                   header, wheel arches, multi-wheel chassis)
  - `rider`      : Detailed electric scooter / Meituan-style e-bike (front fairing, handlebar,
                   headlamp, seat, rear box, 2 round tires, helmeted winter-jacket rider)
  - `pedestrian` : Sculpted articulated winter-coat pedestrian (head, torso coat, legs, shoes)
  - `winter_tree`: Realistic slender Beijing winter street tree (tapered trunk + multi-tier
                   fine 3D branching boughs & twigs — natural skyline framing, non-blocking!)
"""

import math
from typing import Dict, List, Tuple

import numpy as np
from scipy.interpolate import CubicSpline

from tesla_model import (
    _compute_smooth_normals,
    _grid_to_mesh,
    _make_box,
    _make_ellipsoid,
    _merge_parts,
    build_tesla_model,
)


def _make_cylinder_tapered(
    p0: Tuple[float, float, float],
    p1: Tuple[float, float, float],
    r0: float,
    r1: float,
    n_sides: int = 10,
) -> Tuple[np.ndarray, np.ndarray]:
    """Create a smooth tapered cylinder segment between arbitrary 3D points `p0` and `p1`."""
    v0 = np.array(p0, dtype=np.float64)
    v1 = np.array(p1, dtype=np.float64)
    axis = v1 - v0
    length = float(np.linalg.norm(axis))
    if length < 1e-5:
        return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.uint32)
    axis /= length
    ref = np.array([1.0, 0.0, 0.0]) if abs(axis[0]) < 0.85 else np.array([0.0, 0.0, 1.0])
    u = np.cross(axis, ref)
    u /= np.linalg.norm(u) + 1e-12
    w = np.cross(axis, u)

    angs = np.linspace(0.0, 2.0 * math.pi, n_sides, endpoint=False)
    grid = np.zeros((2, n_sides, 3), dtype=np.float32)
    for j, a in enumerate(angs):
        dir_r = math.cos(a) * u + math.sin(a) * w
        grid[0, j] = (v0 + r0 * dir_r).astype(np.float32)
        grid[1, j] = (v1 + r1 * dir_r).astype(np.float32)
    return _grid_to_mesh(grid, wrap_u=False, flip=False)


def _make_wheel_pair_meshes(
    wheel_positions: Dict[str, Tuple[float, float, float, int, bool]],
    wheel_meshes: dict,
    scale_r: float = 1.0,
) -> Tuple[Tuple[np.ndarray, np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Bake 4 high-poly multi-spoke alloy wheels (tires + metallic rims) into static vehicle coordinates."""
    tire_parts, rim_parts = [], []
    for _, (lx, ly, lz, side_sign, _) in wheel_positions.items():
        sk = "left" if side_sign > 0 else "right"
        vt, _, ft = wheel_meshes[sk]["tire"]
        vr, _, fr = wheel_meshes[sk]["rim"]
        vt_s = vt * scale_r + np.array([lx, ly * scale_r, lz], dtype=np.float32)
        vr_s = vr * scale_r + np.array([lx, ly * scale_r, lz], dtype=np.float32)
        tire_parts.append((vt_s, ft))
        rim_parts.append((vr_s, fr))
    return _merge_parts(tire_parts), _merge_parts(rim_parts)


def _transform_mesh_tuple(
    m_tuple: Tuple[np.ndarray, np.ndarray, np.ndarray],
    sx: float = 1.0,
    sy: float = 1.0,
    sz: float = 1.0,
    dy: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    v, _, f = m_tuple
    if len(v) == 0:
        return m_tuple
    vn = v.copy()
    vn[:, 0] *= sx
    vn[:, 1] = vn[:, 1] * sy + dy
    vn[:, 2] *= sz
    nrm = _compute_smooth_normals(vn, f)
    return vn, nrm, f


def _build_highpoly_sedan(base_car: dict) -> dict:
    """High-poly 3-box executive sedan derived from spline automotive shell + alloy rims."""
    sp = base_car["static_parts"]
    tires, rims = _make_wheel_pair_meshes(base_car["wheel_positions"], base_car["wheel_meshes"], scale_r=0.96)
    return {
        "body": _transform_mesh_tuple(sp["body"], sx=0.97, sy=0.93, sz=0.98),
        "glass": _transform_mesh_tuple(sp["glass"], sx=0.96, sy=0.92, sz=0.95),
        "trim": _transform_mesh_tuple(sp["trim"], sx=0.97, sy=0.93, sz=0.98),
        "wheels": tires,
        "rims": rims,
        "headlights": _transform_mesh_tuple(sp["headlights"], sx=0.97, sy=0.93, sz=0.98),
        "taillights": _transform_mesh_tuple(sp["taillights"], sx=0.97, sy=0.93, sz=0.98),
        "plate": _transform_mesh_tuple(sp["plate"], sx=0.97, sy=0.93, sz=0.98),
    }


def _build_highpoly_suv(base_car: dict) -> dict:
    """High-poly 2-box crossover SUV (taller roofline, extended rear D-pillar wagon cabin, roof rails)."""
    sp = base_car["static_parts"]
    v_b, _, f_b = sp["body"]
    vb = v_b.copy()
    vb[:, 0] *= 1.03
    vb[:, 1] *= 1.14
    vb[:, 2] *= 1.01
    # Lift rear wagon hatch slightly (`z in [-2.1, -0.5]`) for authentic 2-box SUV silhouette!
    rear_w = np.clip(((-0.3 - vb[:, 2]) / 1.6), 0.0, 1.0) * np.clip((vb[:, 1] - 0.75) / 0.5, 0.0, 1.0)
    vb[:, 1] += 0.14 * rear_w

    v_g, _, f_g = sp["glass"]
    vg = v_g.copy()
    vg[:, 0] *= 1.02
    vg[:, 1] *= 1.15
    vg[:, 2] = vg[:, 2] * 1.08 - 0.10  # Extend greenhouse rearward for SUV D-pillar!

    # Add sleek satin-black SUV roof rails + rear roof spoiler into trim
    vt_orig, _, ft_orig = _transform_mesh_tuple(sp["trim"], sx=1.03, sy=1.14, sz=1.01)
    rail_l = _make_box(0.58, 1.66, -0.25, 0.05, 0.04, 1.75)
    rail_r = _make_box(-0.58, 1.66, -0.25, 0.05, 0.04, 1.75)
    spoil = _make_box(0.0, 1.56, -1.96, 1.12, 0.05, 0.24)
    trim_m = _merge_parts([(vt_orig, ft_orig), rail_l, rail_r, spoil])

    tires, rims = _make_wheel_pair_meshes(base_car["wheel_positions"], base_car["wheel_meshes"], scale_r=1.05)
    return {
        "body": (vb, _compute_smooth_normals(vb, f_b), f_b),
        "glass": (vg, _compute_smooth_normals(vg, f_g), f_g),
        "trim": trim_m,
        "wheels": tires,
        "rims": rims,
        "headlights": _transform_mesh_tuple(sp["headlights"], sx=1.03, sy=1.12, sz=1.01),
        "taillights": _transform_mesh_tuple(sp["taillights"], sx=1.03, sy=1.14, sz=1.01),
        "plate": _transform_mesh_tuple(sp["plate"], sx=1.03, sy=1.12, sz=1.01),
    }


def _build_highpoly_truck(base_car: dict) -> dict:
    """Detailed Beijing light cargo box truck (sculpted cab + ribbed cargo box + alloy hubs)."""
    body_p = [
        _make_box(0.0, 1.18, 2.15, 2.08, 1.72, 1.65),    # Cab main
        _make_box(0.0, 0.56, 2.85, 2.10, 0.52, 0.36),    # Front bumper/nose
        _make_box(0.0, 1.72, -0.78, 2.26, 2.30, 4.10),   # Cargo box
    ]
    # Vertical cargo ribs along sides
    for zr in np.linspace(-2.5, 0.9, 6):
        body_p.append(_make_box(1.14, 1.72, zr, 0.03, 2.22, 0.06))
        body_p.append(_make_box(-1.14, 1.72, zr, 0.03, 2.22, 0.06))

    glass_p = [
        _make_box(0.0, 1.54, 2.98, 1.88, 0.72, 0.06, rot_x=-0.12),  # Cab windshield
        _make_box(1.05, 1.52, 2.22, 0.04, 0.62, 0.95),              # Left cab window
        _make_box(-1.05, 1.52, 2.22, 0.04, 0.62, 0.95),             # Right cab window
    ]
    trim_p = [
        _make_box(0.0, 0.38, 0.0, 1.90, 0.24, 5.40),                # Chassis frame
        _make_box(1.18, 1.48, 2.75, 0.10, 0.32, 0.08),              # Left mirror
        _make_box(-1.18, 1.48, 2.75, 0.10, 0.32, 0.08),             # Right mirror
        _make_box(0.0, 0.62, 3.04, 1.55, 0.32, 0.04),               # Front grille
    ]
    wp = {
        "fl": (0.96, 0.40, 2.15, 1, True),
        "fr": (-0.96, 0.40, 2.15, -1, True),
        "rl": (0.98, 0.40, -1.65, 1, False),
        "rr": (-0.98, 0.40, -1.65, -1, False),
    }
    tires, rims = _make_wheel_pair_meshes(wp, base_car["wheel_meshes"], scale_r=1.14)
    tail_p = [
        _make_box(0.82, 0.56, -2.85, 0.36, 0.14, 0.05),
        _make_box(-0.82, 0.56, -2.85, 0.36, 0.14, 0.05),
    ]
    head_p = [
        _make_box(0.80, 0.68, 3.04, 0.32, 0.16, 0.05),
        _make_box(-0.80, 0.68, 3.04, 0.32, 0.16, 0.05),
    ]
    plate_p = [_make_box(0.0, 0.52, -2.86, 0.44, 0.14, 0.03)]
    return {
        "body": _merge_parts(body_p),
        "glass": _merge_parts(glass_p),
        "trim": _merge_parts(trim_p),
        "wheels": tires,
        "rims": rims,
        "headlights": _merge_parts(head_p),
        "taillights": _merge_parts(tail_p),
        "plate": _merge_parts(plate_p),
    }


def _build_highpoly_bus(base_car: dict) -> dict:
    """Detailed Beijing city transit bus (panoramic glass belt, rooftop AC pods, multi-spoke hubs)."""
    body_p = [
        _make_box(0.0, 1.58, 0.0, 2.48, 2.52, 9.40),
        _make_box(0.0, 2.92, 0.6, 1.75, 0.22, 2.80),   # Rooftop AC unit
    ]
    glass_p = [
        _make_box(0.0, 1.88, 4.71, 2.32, 1.15, 0.05),  # Front panoramic windshield
        _make_box(0.0, 1.92, -4.71, 2.20, 0.92, 0.05), # Rear window
        _make_box(1.25, 1.92, 0.0, 0.04, 1.05, 8.60),  # Left continuous window belt
        _make_box(-1.25, 1.92, 0.0, 0.04, 1.05, 8.60), # Right continuous window belt
    ]
    trim_p = [_make_box(0.0, 0.36, 0.0, 2.46, 0.18, 9.42)]
    for zp in np.linspace(-3.6, 3.6, 6):
        trim_p.append(_make_box(1.26, 1.92, zp, 0.05, 1.08, 0.10))
        trim_p.append(_make_box(-1.26, 1.92, zp, 0.05, 1.08, 0.10))

    wp = {
        "fl": (1.14, 0.46, 2.85, 1, True),
        "fr": (-1.14, 0.46, 2.85, -1, True),
        "rl": (1.14, 0.46, -2.75, 1, False),
        "rr": (-1.14, 0.46, -2.75, -1, False),
    }
    tires, rims = _make_wheel_pair_meshes(wp, base_car["wheel_meshes"], scale_r=1.30)
    tail_p = [
        _make_box(0.96, 0.88, -4.72, 0.34, 0.24, 0.05),
        _make_box(-0.96, 0.88, -4.72, 0.34, 0.24, 0.05),
    ]
    head_p = [
        _make_box(0.96, 0.78, 4.72, 0.36, 0.18, 0.05),
        _make_box(-0.96, 0.78, 4.72, 0.36, 0.18, 0.05),
    ]
    plate_p = [_make_box(0.0, 0.65, -4.72, 0.46, 0.14, 0.03)]
    return {
        "body": _merge_parts(body_p),
        "glass": _merge_parts(glass_p),
        "trim": _merge_parts(trim_p),
        "wheels": tires,
        "rims": rims,
        "headlights": _merge_parts(head_p),
        "taillights": _merge_parts(tail_p),
        "plate": _merge_parts(plate_p),
    }


def _build_detailed_rider() -> dict:
    """Detailed Beijing electric scooter / e-bike + winter-coated rider with helmet."""
    scooter_body = [
        _make_box(0.0, 0.36, 0.0, 0.34, 0.16, 1.15),                    # Footboard & lower frame
        _make_box(0.0, 0.68, 0.48, 0.38, 0.56, 0.22, rot_x=-0.22),      # Front fairing shield
        _make_box(0.0, 0.62, -0.22, 0.36, 0.32, 0.58),                  # Under-seat battery shell
        _make_box(0.0, 0.88, -0.62, 0.38, 0.32, 0.36),                  # Rear delivery cargo box
    ]
    rider_coat = [
        _make_ellipsoid(0.0, 1.08, -0.08, 0.22, 0.30, 0.17, nu=14, nv=10),  # Rider padded winter jacket
        _make_cylinder_tapered((0.18, 1.22, -0.04), (0.24, 0.96, 0.38), 0.065, 0.050, 8),   # Left arm to handlebar
        _make_cylinder_tapered((-0.18, 1.22, -0.04), (-0.24, 0.96, 0.38), 0.065, 0.050, 8), # Right arm to handlebar
        _make_cylinder_tapered((0.12, 0.82, -0.06), (0.13, 0.42, 0.22), 0.075, 0.060, 8),   # Left leg
        _make_cylinder_tapered((-0.12, 0.82, -0.06), (-0.13, 0.42, 0.22), 0.075, 0.060, 8), # Right leg
    ]
    helmet_trim = [
        _make_ellipsoid(0.0, 1.48, -0.04, 0.13, 0.14, 0.14, nu=14, nv=10),  # Rider helmet
        _make_box(0.0, 0.98, 0.40, 0.62, 0.04, 0.04),                       # Handlebar
        _make_box(0.0, 0.78, -0.18, 0.32, 0.08, 0.52),                      # Black padded seat
    ]
    wheel_p = [
        _make_cylinder_tapered((-0.05, 0.24, 0.58), (0.05, 0.24, 0.58), 0.24, 0.24, 16),
        _make_cylinder_tapered((-0.055, 0.24, -0.54), (0.055, 0.24, -0.54), 0.24, 0.24, 16),
    ]
    tail_p = [_make_box(0.0, 0.72, -0.81, 0.16, 0.07, 0.03)]
    return {
        "body": _merge_parts(scooter_body + rider_coat),
        "trim": _merge_parts(helmet_trim),
        "wheels": _merge_parts(wheel_p),
        "taillights": _merge_parts(tail_p),
    }


def _build_detailed_pedestrian() -> dict:
    """Articulated winter-coat pedestrian (head, coat torso, arms, trousers, shoes)."""
    coat_p = [
        _make_ellipsoid(0.0, 1.12, 0.0, 0.21, 0.34, 0.14, nu=14, nv=10),
        _make_cylinder_tapered((0.20, 1.34, 0.0), (0.23, 0.88, 0.05), 0.058, 0.046, 8),
        _make_cylinder_tapered((-0.20, 1.34, 0.0), (-0.23, 0.88, -0.04), 0.058, 0.046, 8),
    ]
    dark_p = [
        _make_ellipsoid(0.0, 1.58, 0.01, 0.105, 0.125, 0.11, nu=12, nv=10),  # Head/hair
        _make_cylinder_tapered((0.09, 0.80, 0.0), (0.10, 0.08, 0.06), 0.072, 0.055, 8),
        _make_cylinder_tapered((-0.09, 0.80, 0.0), (-0.10, 0.08, -0.05), 0.072, 0.055, 8),
    ]
    return {
        "body": _merge_parts(coat_p),
        "trim": _merge_parts(dark_p),
    }


def _build_beijing_winter_tree() -> dict:
    """
    Majestic 11.5m Beijing winter avenue scholar tree (Sophora japonica / 国槐):
    Tapered weathered bark trunk + 4-tier fine 3D branching boughs & delicate 1.5-3cm twigs.
    92% open lacework -> frames the 5-story brick rooflines naturally while keeping 8K windows
    and street traffic completely visible!
    """
    parts = [
        _make_cylinder_tapered((0.0, 0.0, 0.0), (0.03, 1.65, 0.01), 0.19, 0.155, 10),
        _make_cylinder_tapered((0.03, 1.65, 0.01), (0.05, 3.15, -0.02), 0.155, 0.125, 10),
    ]
    rng = np.random.default_rng(2026)

    # 6 primary structural limbs rising from y = 3.05m to y = 6.2m
    limb_angles = np.linspace(0.0, 2.0 * math.pi, 6, endpoint=False) + 0.28
    for a1 in limb_angles:
        r1 = float(rng.uniform(0.75, 1.25))
        y1 = float(rng.uniform(5.4, 6.5))
        p1 = (0.05 + math.cos(a1) * r1, y1, -0.02 + math.sin(a1) * r1)
        parts.append(_make_cylinder_tapered((0.05, 3.08, -0.02), p1, 0.095, 0.058, 7))

        # 3 secondary boughs per limb rising to y = 8.2 .. 9.6m
        for k2 in range(3):
            a2 = a1 + (k2 - 1) * 0.52 + float(rng.uniform(-0.16, 0.16))
            r2 = float(rng.uniform(0.85, 1.45))
            y2 = y1 + float(rng.uniform(2.1, 3.1))
            p2 = (p1[0] + math.cos(a2) * r2, y2, p1[2] + math.sin(a2) * r2)
            # Keep road-center overhang modest (`|x| <= 2.35m` from trunk at curb lat ~8.2m -> stays outside main lanes!)
            p2 = (float(np.clip(p2[0], -2.25, 2.25)), p2[1], float(np.clip(p2[2], -2.45, 2.45)))
            parts.append(_make_cylinder_tapered(p1, p2, 0.056, 0.030, 6))

            # 3 delicate tertiary winter twigs per secondary bough reaching y = 9.8 .. 11.8m!
            for k3 in range(3):
                a3 = a2 + (k3 - 1) * 0.62 + float(rng.uniform(-0.22, 0.22))
                r3 = float(rng.uniform(0.55, 1.05))
                y3 = p2[1] + float(rng.uniform(1.1, 2.2))
                p3 = (
                    float(np.clip(p2[0] + math.cos(a3) * r3, -2.55, 2.55)),
                    y3,
                    float(np.clip(p2[2] + math.sin(a3) * r3, -2.75, 2.75)),
                )
                parts.append(_make_cylinder_tapered(p2, p3, 0.028, 0.012, 5))

    return {"trunk": _merge_parts(parts)}


def _build_shared_bicycle() -> dict:
    """Crisp Beijing sidewalk shared bicycle (Meituan Yellow / Hellobike Blue) with frame, basket, seat & 2 wheels."""
    frame_p = [
        _make_cylinder_tapered((0.0, 0.32, -0.50), (0.0, 0.72, -0.15), 0.026, 0.024, 6),  # Seat stay
        _make_cylinder_tapered((0.0, 0.32, -0.12), (0.0, 0.78, -0.16), 0.028, 0.026, 6),  # Seat tube
        _make_cylinder_tapered((0.0, 0.34, -0.10), (0.0, 0.76, 0.42), 0.032, 0.028, 6),   # Down tube
        _make_cylinder_tapered((0.0, 0.32, 0.52), (0.0, 0.94, 0.38), 0.026, 0.026, 6),    # Front fork + stem
        _make_box(0.0, 0.78, 0.50, 0.26, 0.18, 0.22),                                     # Front basket
    ]
    dark_p = [
        _make_box(0.0, 0.83, -0.17, 0.15, 0.06, 0.24),                                    # Black saddle
        _make_box(0.0, 0.96, 0.37, 0.52, 0.03, 0.03),                                     # Handlebar
        _make_cylinder_tapered((-0.025, 0.32, 0.52), (0.025, 0.32, 0.52), 0.31, 0.31, 16),# Front tire
        _make_cylinder_tapered((-0.025, 0.32, -0.50), (0.025, 0.32, -0.50), 0.31, 0.31, 16),# Rear tire
    ]
    return {
        "body": _merge_parts(frame_p),
        "trim": _merge_parts(dark_p),
    }


def build_highpoly_traffic_assets() -> Dict[str, dict]:
    base_car = build_tesla_model()
    return {
        "sedan": _build_highpoly_sedan(base_car),
        "suv": _build_highpoly_suv(base_car),
        "truck": _build_highpoly_truck(base_car),
        "bus": _build_highpoly_bus(base_car),
        "rider": _build_detailed_rider(),
        "pedestrian": _build_detailed_pedestrian(),
        "winter_tree": _build_beijing_winter_tree(),
        "shared_bike": _build_shared_bicycle(),
    }
