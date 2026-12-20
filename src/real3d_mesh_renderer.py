"""
RTX ModernGL 4x MSAA Photorealistic Real-World Textured 3D City & FSD Renderer (V2.5).

Renders:
  1. 2048x2048 Real-World Ground Orthophoto (real asphalt, lane lines, crosswalks, curbs)
  2. Solid 3D Extruded Roadside Building Volumes with Multi-View Stitched REAL Building
     Facade Textures (2048x384 per side — actual Beijing brick buildings, windows, shop signs!)
     + Architectural Rooftops for true Google-Earth-3D / Apple-Maps-Flyover aerial views!
  3. Subtle Non-Obstructive 3D Street Trees at true metric trunk positions
  4. Luminous Tesla FSD Blue Predicted Path Ribbon over the real street
  5. Detailed Pearl White Ego Tesla Model 3/Y + Metric-Depth Point-Cloud-Fitted Accurate
     3D Vehicles in their REAL paint colors with FSD 3D oriented wireframes & brake lights
"""

import math
import os
from typing import Dict, List, Tuple
import cv2
import moderngl
import numpy as np

from fsd_assets import build_all_fsd_assets
from fsd_renderer import (
    OBJ_FS,
    OBJ_VS,
    RIBBON_FS,
    RIBBON_VS,
    SHADOW_FS,
    SHADOW_VS,
    mat4_pos_yaw_scale,
    mat4_wheel_in_world,
)
from real3d_renderer import (
    ORTHO_FS,
    ORTHO_VS,
    WIRE_FS,
    WIRE_VS,
    _make_unit_wire_box,
    sample_metric_tracks_at_frame,
)
from renderer_gl import mat4_look_at, mat4_perspective
from tesla_model import build_tesla_model


# Textured 3D Real Building Facade + Architectural Roof/Side/Parapet Shader
FACADE_VS = """
#version 330 core
in vec3 in_pos;
in vec3 in_normal;
in vec2 in_uv;
in vec3 in_tint;      // per-block architectural side/roof RGB tint
in float in_is_tex;   // 1.0 = front real-photo facade wall, 0.0 = gable side / roof / parapet

uniform mat4 u_vp;
out vec3 v_wp;
out vec3 v_n;
out vec2 v_uv;
out vec3 v_tint;
out float v_is_tex;

void main() {
    v_wp = in_pos;
    v_n = in_normal;
    v_uv = in_uv;
    v_tint = in_tint;
    v_is_tex = in_is_tex;
    gl_Position = u_vp * vec4(in_pos, 1.0);
}
"""

FACADE_FS = """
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

void main() {
    vec3 N = normalize(v_n);
    vec3 L = normalize(vec3(0.42, 0.84, 0.34));
    float ndl = max(dot(N, L), 0.0);
    float base_ao = smoothstep(0.0, 1.5, v_wp.y) * 0.16 + 0.84;

    vec3 col;
    if (v_is_tex > 0.5) {
        vec4 s = texture(u_tex_facade, v_uv);
        // Real camera photo already carries daylight; keep crisp contrast & gentle sidewalk contact AO
        vec3 base_c = mix(v_tint * 0.92, s.rgb, smoothstep(0.05, 0.40, s.a));
        // Subtle roofline cornice shadow near top of facade
        col = base_c * (0.94 + 0.10 * ndl) * base_ao;
    } else {
        // Freestanding architectural roof, brick/concrete gable side walls & parapet trim
        float shade = 0.66 + 0.36 * ndl;
        if (N.y > 0.7) {
            // Subtle architectural roof membrane grid + parapet inner border shadow
            float gx = smoothstep(0.94, 1.0, abs(fract(v_wp.x * 0.25) * 2.0 - 1.0));
            float gz = smoothstep(0.94, 1.0, abs(fract(v_wp.z * 0.25) * 2.0 - 1.0));
            float rgrid = 1.0 - 0.045 * max(gx, gz);
            float rim_ao = smoothstep(0.0, 0.10, min(v_uv.x, 1.0 - v_uv.x)) * smoothstep(0.0, 0.10, min(v_uv.y, 1.0 - v_uv.y));
            col = v_tint * shade * rgrid * (0.86 + 0.14 * rim_ao);
        } else {
            // Side gable walls & parapet ledges match each building's real brick/stone tone
            col = v_tint * shade * base_ao;
        }
    }

    float dist = length(v_wp.xz - u_ego_pos.xz);
    float fog = smoothstep(u_fog_start, u_fog_end, dist);
    col = mix(col, u_fog_col, fog);

    // Gentle proximity fade if camera flies very close to a building
    float cam_d = length(u_eye_pos - v_wp);
    float alpha = smoothstep(2.2, 5.8, cam_d);
    fragColor = vec4(clamp(col, 0.0, 1.0), alpha);
}
"""


def _append_quad(verts: list, p0, p1, p2, p3, nrm, uv0, uv1, uv2, uv3, tint, is_tex: float):
    nx, ny, nz = nrm
    tr, tg, tb = tint
    for p, uv in ((p0, uv0), (p1, uv1), (p2, uv2), (p0, uv0), (p2, uv2), (p3, uv3)):
        verts.append((p[0], p[1], p[2], nx, ny, nz, uv[0], uv[1], tr, tg, tb, is_tex))


def _build_extruded_facade_mesh(spine: dict, fac_cfg: dict, side_sign: float, extrude_depth: float = 14.0) -> np.ndarray:
    """
    Build crisp freestanding architectural 3D Beijing building blocks along one side of the street:
      - Street-facing wall UV-mapped directly to the Best-View MVS real building photo!
      - Closed side gable walls (tinted from each block's own brick/stone facade RGB) & alley gaps!
      - Architectural flat concrete roof + 0.55m raised perimeter parapet rim + subtle rooftop penthouse!
    Returns interleaved float32 (N, 12): pos(3), normal(3), uv(2), tint(3), is_tex(1).
    """
    sx = np.array(spine["x"], dtype=np.float64)
    sz = np.array(spine["z"], dtype=np.float64)
    sp = np.array(spine["psi"], dtype=np.float64)
    h_max = float(fac_cfg["h_tex_max"])
    n = len(sx)

    blocks = fac_cfg.get("blocks")
    if not blocks:
        lats = np.array(fac_cfg["lats"], dtype=np.float64)
        heights = np.array(fac_cfg["heights"], dtype=np.float64)
        blocks = [{"i0": 0, "i1": n - 1, "lat": float(np.median(lats)), "height": float(np.median(heights)), "depth": extrude_depth, "side_rgb": [0.62, 0.58, 0.56]}]

    verts = []
    roof_tint = (0.58, 0.61, 0.66)
    parapet_tint = (0.72, 0.74, 0.77)

    for b_idx, blk in enumerate(blocks):
        i0 = max(0, int(blk["i0"]))
        i1 = min(n - 1, int(blk["i1"]))
        if i1 <= i0:
            continue
        lat_in = float(blk["lat"])
        h_blk = float(blk["height"])
        d_blk = float(blk.get("depth", extrude_depth))
        side_tint = tuple(float(v) for v in blk.get("side_rgb", [0.62, 0.58, 0.55]))
        vt = max(0.0, 1.0 - h_blk / h_max)

        def _pt(idx: int, lat_off: float, y: float):
            c_i, s_i = math.cos(sp[idx]), math.sin(sp[idx])
            l_s = side_sign * lat_off
            return (float(sx[idx] + l_s * c_i), float(y), float(sz[idx] - l_s * s_i))

        # 1. Street-facing REAL PHOTO wall + architectural rooftop + outer back wall + parapet rim per spine segment
        for i in range(i0, i1):
            u0 = i / float(n - 1)
            u1 = (i + 1) / float(n - 1)
            c0, s0 = math.cos(sp[i]), math.sin(sp[i])
            nx_in, nz_in = -side_sign * c0, side_sign * s0

            fb0 = _pt(i, lat_in, 0.0);           ft0 = _pt(i, lat_in, h_blk)
            fb1 = _pt(i + 1, lat_in, 0.0);       ft1 = _pt(i + 1, lat_in, h_blk)
            bb0 = _pt(i, lat_in + d_blk, 0.0);   bt0 = _pt(i, lat_in + d_blk, h_blk)
            bb1 = _pt(i + 1, lat_in + d_blk, 0.0); bt1 = _pt(i + 1, lat_in + d_blk, h_blk)

            # Street-facing textured wall (real Beijing brick/windows/shop signs!)
            _append_quad(verts, fb0, fb1, ft1, ft0, (nx_in, 0.0, nz_in), (u0, 1.0), (u1, 1.0), (u1, vt), (u0, vt), side_tint, 1.0)
            # Outer back wall
            _append_quad(verts, bb0, bt0, bt1, bb1, (-nx_in, 0.0, -nz_in), (0, 1), (0, 0), (1, 0), (1, 1), side_tint, 0.0)
            # Flat architectural rooftop slab (uv maps [0..1] across block length & depth for subtle edge AO)
            ru0 = (i - i0) / float(max(1, i1 - i0))
            ru1 = (i + 1 - i0) / float(max(1, i1 - i0))
            _append_quad(verts, ft0, ft1, bt1, bt0, (0.0, 1.0, 0.0), (ru0, 0.0), (ru1, 0.0), (ru1, 1.0), (ru0, 1.0), roof_tint, 0.0)

            # Crisp 0.55m raised architectural front & back roofline parapet trim!
            hp = h_blk + 0.52
            w_p = 0.45
            pf_i0 = _pt(i, lat_in, hp);         pf_i1 = _pt(i + 1, lat_in, hp)
            pf_o0 = _pt(i, lat_in + w_p, hp);   pf_o1 = _pt(i + 1, lat_in + w_p, hp)
            pf_b0 = _pt(i, lat_in + w_p, h_blk); pf_b1 = _pt(i + 1, lat_in + w_p, h_blk)
            _append_quad(verts, ft0, ft1, pf_i1, pf_i0, (nx_in, 0.0, nz_in), (0, 1), (1, 1), (1, 0), (0, 0), parapet_tint, 0.0)
            _append_quad(verts, pf_i0, pf_i1, pf_o1, pf_o0, (0.0, 1.0, 0.0), (0, 0), (1, 0), (1, 1), (0, 1), parapet_tint, 0.0)
            _append_quad(verts, pf_b0, pf_o0, pf_o1, pf_b1, (-nx_in, 0.0, -nz_in), (0, 1), (0, 0), (1, 0), (1, 1), parapet_tint, 0.0)

        # 2. Closed Gable End-Cap Walls at i0 (facing rearward) and i1 (facing forward into alley gap!)
        c_s, s_s = math.cos(sp[i0]), math.sin(sp[i0])
        _append_quad(
            verts,
            _pt(i0, lat_in, 0.0), _pt(i0, lat_in + d_blk, 0.0), _pt(i0, lat_in + d_blk, h_blk + 0.52), _pt(i0, lat_in, h_blk + 0.52),
            (-s_s, 0.0, -c_s), (0, 1), (1, 1), (1, 0), (0, 0), side_tint, 0.0,
        )
        c_e, s_e = math.cos(sp[i1]), math.sin(sp[i1])
        _append_quad(
            verts,
            _pt(i1, lat_in, 0.0), _pt(i1, lat_in, h_blk + 0.52), _pt(i1, lat_in + d_blk, h_blk + 0.52), _pt(i1, lat_in + d_blk, 0.0),
            (s_e, 0.0, c_e), (0, 1), (0, 0), (1, 0), (1, 1), side_tint, 0.0,
        )

        # 3. Subtle Rooftop Mechanical Penthouse Box (adds authentic 3D city roofline depth!)
        im = (i0 + i1) // 2
        if i1 - i0 >= 12:
            p0_i, p1_i = max(i0 + 3, im - 3), min(i1 - 3, im + 3)
            pl0, pl1 = lat_in + 3.2, lat_in + 7.6
            ph0, ph1 = h_blk, h_blk + 1.85
            pent_tint = (0.64, 0.67, 0.71)
            cm, sm = math.cos(sp[im]), math.sin(sp[im])
            nx_m, nz_m = -side_sign * cm, side_sign * sm
            # Top + 4 sides of rooftop box
            _append_quad(verts, _pt(p0_i, pl0, ph1), _pt(p1_i, pl0, ph1), _pt(p1_i, pl1, ph1), _pt(p0_i, pl1, ph1), (0, 1, 0), (0, 0), (1, 0), (1, 1), (0, 1), parapet_tint, 0.0)
            _append_quad(verts, _pt(p0_i, pl0, ph0), _pt(p1_i, pl0, ph0), _pt(p1_i, pl0, ph1), _pt(p0_i, pl0, ph1), (nx_m, 0, nz_m), (0, 1), (1, 1), (1, 0), (0, 0), pent_tint, 0.0)
            _append_quad(verts, _pt(p0_i, pl1, ph0), _pt(p0_i, pl1, ph1), _pt(p1_i, pl1, ph1), _pt(p1_i, pl1, ph0), (-nx_m, 0, -nz_m), (0, 1), (0, 0), (1, 0), (1, 1), pent_tint, 0.0)
            _append_quad(verts, _pt(p0_i, pl0, ph0), _pt(p0_i, pl1, ph0), _pt(p0_i, pl1, ph1), _pt(p0_i, pl0, ph1), (-sm, 0, -cm), (0, 1), (1, 1), (1, 0), (0, 0), pent_tint, 0.0)
            _append_quad(verts, _pt(p1_i, pl0, ph0), _pt(p1_i, pl0, ph1), _pt(p1_i, pl1, ph1), _pt(p1_i, pl1, ph0), (sm, 0, cm), (0, 1), (0, 0), (1, 0), (1, 1), pent_tint, 0.0)

    return np.array(verts, dtype=np.float32)


class Real3DMeshWorldRenderer:
    def __init__(self, scene: dict, asset_dir: str, width: int = 1920, height: int = 1080, samples: int = 4):
        self.scene = scene
        self.width = width
        self.height = height
        self.steer_ratio = 14.5
        self.wheelbase = 2.88

        self.ctx = moderngl.create_standalone_context()
        self.ctx.enable(moderngl.DEPTH_TEST | moderngl.BLEND)
        self.ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA

        # Offscreen FBO (4x MSAA when samples > 1, or readable texture + depth_texture when samples <= 1)
        if samples > 1:
            self.fbo_msaa = self.ctx.framebuffer(
                color_attachments=[self.ctx.renderbuffer((width, height), components=4, samples=samples)],
                depth_attachment=self.ctx.depth_renderbuffer((width, height), samples=samples),
            )
            self.tex_depth = None
        else:
            self.tex_col = self.ctx.texture((width, height), 4)
            self.tex_depth = self.ctx.depth_texture((width, height))
            self.fbo_msaa = self.ctx.framebuffer(
                color_attachments=[self.tex_col],
                depth_attachment=self.tex_depth,
            )
        self.tex_res = self.ctx.texture((width, height), 4)
        self.fbo_res = self.ctx.framebuffer(color_attachments=[self.tex_res])

        # Shaders
        self.prog_ortho  = self.ctx.program(vertex_shader=ORTHO_VS, fragment_shader=ORTHO_FS)
        self.prog_facade = self.ctx.program(vertex_shader=FACADE_VS, fragment_shader=FACADE_FS)
        self.prog_obj    = self.ctx.program(vertex_shader=OBJ_VS, fragment_shader=OBJ_FS)
        self.prog_shd    = self.ctx.program(vertex_shader=SHADOW_VS, fragment_shader=SHADOW_FS)
        self.prog_rib    = self.ctx.program(vertex_shader=RIBBON_VS, fragment_shader=RIBBON_FS)
        self.prog_wire   = self.ctx.program(vertex_shader=WIRE_VS, fragment_shader=WIRE_FS)

        # Clean Beijing daylight atmospheric sky/fog palette + harmonized urban ground tone
        self.fog_col = (0.845, 0.870, 0.905)
        self.base_floor = (0.715, 0.732, 0.758)
        self.roof_col = (0.580, 0.610, 0.660)
        self.fog_start = 40.0
        self.fog_end = 96.0

        # 1. Load 2048x2048 Real Ground Orthophoto
        ortho_path = os.path.join(asset_dir, scene["meta"]["ortho_png"])
        o_bgra = cv2.imread(ortho_path, cv2.IMREAD_UNCHANGED)
        o_rgb = cv2.cvtColor(o_bgra[:, :, :3], cv2.COLOR_BGR2RGB)
        o_a = o_bgra[:, :, 3]
        oh, ow = o_rgb.shape[:2]
        self.tex_ortho_rgb = self.ctx.texture((ow, oh), 3, data=o_rgb.tobytes())
        self.tex_ortho_rgb.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
        self.tex_ortho_rgb.build_mipmaps()
        self.tex_ortho_rgb.anisotropy = 8.0
        self.tex_ortho_rgb.repeat_x = False
        self.tex_ortho_rgb.repeat_y = False

        self.tex_ortho_a = self.ctx.texture((ow, oh), 1, data=o_a.tobytes())
        self.tex_ortho_a.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.tex_ortho_a.repeat_x = False
        self.tex_ortho_a.repeat_y = False

        x_min, x_max, z_min, z_max = [float(v) for v in scene["meta"]["ortho_bounds"]]
        pad_g = 140.0
        gx0, gx1 = x_min - pad_g, x_max + pad_g
        gz0, gz1 = z_min - pad_g, z_max + pad_g
        u0, u1 = (gx0 - x_min) / (x_max - x_min), (gx1 - x_min) / (x_max - x_min)
        v0, v1 = (gz0 - z_min) / (z_max - z_min), (gz1 - z_min) / (z_max - z_min)
        ortho_q = np.array([
            gx0, 0.0, gz0, u0, v0,   gx1, 0.0, gz0, u1, v0,   gx1, 0.0, gz1, u1, v1,
            gx0, 0.0, gz0, u0, v0,   gx1, 0.0, gz1, u1, v1,   gx0, 0.0, gz1, u0, v1,
        ], dtype=np.float32)
        self.vao_ortho = self.ctx.vertex_array(self.prog_ortho, [(self.ctx.buffer(ortho_q.tobytes()), "3f 2f", "in_pos", "in_uv")])

        # 2. Load & Build Extruded Solid 3D Real-Textured Building Volumes (Left & Right!)
        self.facade_vaos = {}
        self.facade_texs = {}
        for side_k, side_sign in (("left", +1.0), ("right", -1.0)):
            f_cfg = scene["facades"][side_k]
            f_path = os.path.join(asset_dir, f_cfg["png"])
            f_bgra = cv2.imread(f_path, cv2.IMREAD_UNCHANGED)
            f_rgba = cv2.cvtColor(f_bgra, cv2.COLOR_BGRA2RGBA)
            fh, fw = f_rgba.shape[:2]
            ftex = self.ctx.texture((fw, fh), 4, data=f_rgba.tobytes())
            ftex.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
            ftex.build_mipmaps()
            ftex.anisotropy = 8.0
            ftex.repeat_x = False
            ftex.repeat_y = False
            self.facade_texs[side_k] = ftex

            fmesh = _build_extruded_facade_mesh(scene["spine"], f_cfg, side_sign, extrude_depth=14.0)
            self.facade_vaos[side_k] = self.ctx.vertex_array(
                self.prog_facade,
                [(self.ctx.buffer(fmesh.tobytes()), "3f 3f 2f 3f 1f", "in_pos", "in_normal", "in_uv", "in_tint", "in_is_tex")],
            )

        # 3. Shadow quad, Ribbon VBO, Wireframe 3D Box VAO
        sq = np.array([-1, -1, 1, -1, 1, 1, -1, -1, 1, 1, -1, 1], dtype=np.float32)
        self.vao_shd = self.ctx.simple_vertex_array(self.prog_shd, self.ctx.buffer(sq.tobytes()), "in_quad")

        self.ribbon_n_seg = 56
        self.ribbon_vbo = self.ctx.buffer(reserve=self.ribbon_n_seg * 6 * 5 * 4)
        self.vao_rib = self.ctx.vertex_array(self.prog_rib, [(self.ribbon_vbo, "3f 2f", "in_pos", "in_uv")])

        self.vao_wire = self.ctx.simple_vertex_array(self.prog_wire, self.ctx.buffer(_make_unit_wire_box().tobytes()), "in_pos")

        # 4. Ego Tesla & 3D Vehicle/VRU/Tree Meshes
        self.tesla = build_tesla_model()
        self.ego_vaos = {k: self._make_obj_vao(v, n, f) for k, (v, n, f) in self.tesla["static_parts"].items()}
        self.wheel_vaos = {
            side: {k: self._make_obj_vao(v, n, f) for k, (v, n, f) in parts.items()}
            for side, parts in self.tesla["wheel_meshes"].items()
        }
        raw_assets = build_all_fsd_assets()
        self.asset_vaos = {
            cn: {pk: self._make_obj_vao(v, n, f) for pk, (v, n, f) in parts.items()}
            for cn, parts in raw_assets.items()
        }
        self.wheel_spin_rad = 0.0

    def _make_obj_vao(self, verts, norms, faces):
        inter = np.hstack([verts.astype(np.float32), norms.astype(np.float32)])
        return self.ctx.vertex_array(
            self.prog_obj,
            [(self.ctx.buffer(inter.tobytes()), "3f 3f", "in_pos", "in_normal")],
            self.ctx.buffer(faces.astype(np.uint32).ravel().tobytes()),
        )

    def _build_ribbon(self, ego_idx: int, half_width: float = 0.84) -> int:
        frames = self.scene["ego_frames"]
        cur = frames[ego_idx]
        ex, ez, psi = cur["ex"], cur["ez"], cur["psi"]
        pts = [(ex, ez, psi, 0.0)]
        cum_d, px, pz, last_psi = 0.0, ex, ez, psi
        for k in range(ego_idx + 1, len(frames)):
            nf = frames[k]
            d = math.hypot(nf["ex"] - px, nf["ez"] - pz)
            if d >= 0.65:
                cum_d += d
                px, pz, last_psi = nf["ex"], nf["ez"], nf["psi"]
                pts.append((px, pz, last_psi, cum_d))
                if cum_d >= 36.0:
                    break
        delta = -math.radians(cur["steer"] / self.steer_ratio)
        kappa = math.tan(delta) / self.wheelbase
        while cum_d < 36.0 and len(pts) < self.ribbon_n_seg + 1:
            step = 0.75
            px += step * math.sin(last_psi + 0.5 * step * kappa)
            pz += step * math.cos(last_psi + 0.5 * step * kappa)
            last_psi += step * kappa
            kappa *= 0.96
            cum_d += step
            pts.append((px, pz, last_psi, cum_d))

        ds_arr = np.array([p[3] for p in pts])
        xs_arr = np.array([p[0] for p in pts])
        zs_arr = np.array([p[1] for p in pts])
        ps_arr = np.unwrap(np.array([p[2] for p in pts]))
        tds = np.linspace(2.0, min(35.0, ds_arr[-1]), self.ribbon_n_seg + 1)
        rx = np.interp(tds, ds_arr, xs_arr)
        rz = np.interp(tds, ds_arr, zs_arr)
        rp = np.interp(tds, ds_arr, ps_arr)

        verts = []
        n_seg = len(tds) - 1
        for i in range(n_seg):
            v0, v1 = i / float(n_seg), (i + 1) / float(n_seg)
            hw0, hw1 = half_width * (1.0 - 0.12 * v0), half_width * (1.0 - 0.12 * v1)
            c0, s0 = math.cos(rp[i]), math.sin(rp[i])
            c1, s1 = math.cos(rp[i + 1]), math.sin(rp[i + 1])
            p0l = (rx[i] + hw0 * c0, 0.036, rz[i] - hw0 * s0, 1.0, v0)
            p0r = (rx[i] - hw0 * c0, 0.036, rz[i] + hw0 * s0, -1.0, v0)
            p1l = (rx[i + 1] + hw1 * c1, 0.036, rz[i + 1] - hw1 * s1, 1.0, v1)
            p1r = (rx[i + 1] - hw1 * c1, 0.036, rz[i + 1] + hw1 * s1, -1.0, v1)
            verts.extend([p0l, p0r, p1r, p0l, p1r, p1l])
        self.ribbon_vbo.write(np.array(verts, dtype=np.float32).tobytes())
        return len(verts)

    def _set_obj_mat(self, base_col, metallic=0.18, roughness=0.28, clearcoat=0.65, emissive=(0.0, 0.0, 0.0), opacity=1.0):
        self.prog_obj["u_base_color"].value = base_col
        self.prog_obj["u_metallic"].value = float(metallic)
        self.prog_obj["u_roughness"].value = float(roughness)
        self.prog_obj["u_clearcoat"].value = float(clearcoat)
        self.prog_obj["u_emissive"].value = emissive
        self.prog_obj["u_opacity"].value = float(opacity)
        self.prog_obj["u_is_building"].value = 0.0

    def _draw_shadow(self, vp_bytes, xw, zw, yaw, rx, rz, col=(0.05, 0.06, 0.09), strength=0.52, ring_mode=0.0):
        m = mat4_pos_yaw_scale(xw, 0.0, zw, yaw, rx, 1.0, rz)
        self.prog_shd["u_vp"].write(vp_bytes)
        self.prog_shd["u_model"].write(m.T.astype(np.float32).tobytes())
        self.prog_shd["u_color"].value = col
        self.prog_shd["u_strength"].value = float(strength)
        self.prog_shd["u_ring_mode"].value = float(ring_mode)
        self.vao_shd.render(moderngl.TRIANGLES)

    def render_frame(
        self,
        ego_idx: int,
        eye_local: Tuple[float, float, float],
        target_local: Tuple[float, float, float],
        fov_y_deg: float = 47.0,
        show_3d_boxes: bool = True,
    ) -> Tuple[np.ndarray, dict]:
        ef = self.scene["ego_frames"][ego_idx]
        ex, ez, psi = ef["ex"], ef["ez"], ef["psi"]
        t_sec = ef["t"]
        dt = 1.0 / float(self.scene["meta"]["fps"])

        self.wheel_spin_rad += (ef["v"] * dt) / 0.345
        delta_rad = -math.radians(ef["steer"] / self.steer_ratio)

        c, s = math.cos(psi), math.sin(psi)
        eye_w = (ex + eye_local[0] * c + eye_local[2] * s, eye_local[1], ez - eye_local[0] * s + eye_local[2] * c)
        tgt_w = (ex + target_local[0] * c + target_local[2] * s, target_local[1], ez - target_local[0] * s + target_local[2] * c)

        proj = mat4_perspective(fov_y_deg, self.width / float(self.height), 0.2, 240.0)
        view = mat4_look_at(eye_w, tgt_w)
        vp = proj @ view
        vp_bytes = vp.T.astype(np.float32).tobytes()

        self.fbo_msaa.use()
        self.ctx.viewport = (0, 0, self.width, self.height)
        self.ctx.enable(moderngl.DEPTH_TEST)
        self.ctx.depth_mask = True
        self.ctx.enable(moderngl.BLEND)
        self.ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
        self.ctx.clear(self.fog_col[0], self.fog_col[1], self.fog_col[2], 1.0, depth=1.0)

        # ---- 1. REAL-WORLD 2048x2048 GROUND ORTHOPHOTO ----
        self.tex_ortho_rgb.use(location=0)
        self.tex_ortho_a.use(location=1)
        self.prog_ortho["u_vp"].write(vp_bytes)
        self.prog_ortho["u_ortho_rgb"].value = 0
        self.prog_ortho["u_ortho_alpha"].value = 1
        self.prog_ortho["u_ego_pos"].value = (float(ex), 0.0, float(ez))
        self.prog_ortho["u_base_floor"].value = self.base_floor
        self.prog_ortho["u_fog_col"].value = self.fog_col
        self.prog_ortho["u_fog_start"].value = self.fog_start
        self.prog_ortho["u_fog_end"].value = self.fog_end
        self.vao_ortho.render(moderngl.TRIANGLES)

        # ---- 2. SOLID EXTRUDED REAL-TEXTURED 3D BEIJING BUILDING VOLUMES ----
        self.prog_facade["u_vp"].write(vp_bytes)
        self.prog_facade["u_ego_pos"].value = (float(ex), 0.0, float(ez))
        self.prog_facade["u_eye_pos"].value = tuple(float(v) for v in eye_w)
        self.prog_facade["u_fog_col"].value = self.fog_col
        self.prog_facade["u_fog_start"].value = self.fog_start
        self.prog_facade["u_fog_end"].value = self.fog_end
        for side_k in ("left", "right"):
            self.facade_texs[side_k].use(location=2)
            self.prog_facade["u_tex_facade"].value = 2
            self.facade_vaos[side_k].render(moderngl.TRIANGLES)

        # ---- 3. LUMINOUS TESLA FSD BLUE PREDICTED PATH RIBBON ----
        n_rib = self._build_ribbon(ego_idx)
        self.ctx.depth_mask = False
        self.prog_rib["u_vp"].write(vp_bytes)
        self.prog_rib["u_time"].value = float(t_sec)
        self.prog_rib["u_speed"].value = float(abs(ef["v"]))
        self.prog_rib["u_blinker_l"].value = float(ef["bL"])
        self.prog_rib["u_blinker_r"].value = float(ef["bR"])
        self.prog_rib["u_is_dark"].value = 0.0
        self.vao_rib.render(moderngl.TRIANGLES, vertices=n_rib)

        # ---- 4. ACCURATE METRIC-DEPTH 3D VEHICLES + SHADOWS + LEAD TARGET LOCK ----
        raw_objs = sample_metric_tracks_at_frame(self.scene["tracks"], ef["f"])
        active_objs = []
        placed_vehs = []
        placed_riders = []
        for obj in sorted(raw_objs, key=lambda o: o["id"]):
            cls = obj["cls"]
            if cls in ("sedan", "suv", "truck", "bus"):
                dx_e, dz_e = obj["xw"] - ex, obj["zw"] - ez
                xv_e = dx_e * c - dz_e * s
                zv_e = dx_e * s + dz_e * c
                ego_lon = 4.65 + (2.1 if cls == "truck" else (3.6 if cls == "bus" else 0.0))
                ego_lat = 2.05 + (0.35 if cls in ("truck", "bus") else 0.0)
                if abs(xv_e) < ego_lat and abs(zv_e) < ego_lon:
                    continue
                too_close = False
                for pv in placed_vehs:
                    ddx, ddz = obj["xw"] - pv["xw"], obj["zw"] - pv["zw"]
                    cp, sp = math.cos(pv["yaw"]), math.sin(pv["yaw"])
                    if abs(ddx * cp - ddz * sp) < 1.85 and abs(ddx * sp + ddz * cp) < 4.25:
                        too_close = True
                        break
                if too_close:
                    continue
                placed_vehs.append(obj)
            elif cls == "rider":
                if any(math.hypot(obj["xw"] - pr["xw"], obj["zw"] - pr["zw"]) < 1.25 for pr in placed_riders):
                    continue
                placed_riders.append(obj)
            active_objs.append(obj)

        # Suppress duplicate YOLO 'person' detections sitting directly on top of a 'rider' (cyclist/scooter)
        if placed_riders:
            active_objs = [
                o for o in active_objs
                if o["cls"] != "pedestrian" or all(math.hypot(o["xw"] - pr["xw"], o["zw"] - pr["zw"]) >= 1.45 for pr in placed_riders)
            ]

        lead_id = -1
        best_lz = 999.0
        for obj in active_objs:
            if obj["cls"] in ("sedan", "suv", "truck", "bus"):
                dx, dz = obj["xw"] - ex, obj["zw"] - ez
                xv, zv = dx * c - dz * s, dx * s + dz * c
                if 3.2 < zv < 34.0 and abs(xv) < 1.9 and zv < best_lz:
                    best_lz = zv
                    lead_id = obj["id"]

        self._draw_shadow(vp_bytes, ex, ez, psi, 1.38, 2.82, (0.04, 0.05, 0.08), 0.62)
        self._draw_shadow(vp_bytes, ex, ez, psi, 1.80, 3.22, (0.16, 0.62, 1.0), 0.24, ring_mode=1.0)
        for obj in active_objs:
            if math.hypot(obj["xw"] - ex, obj["zw"] - ez) > 72.0:
                continue
            cls = obj["cls"]
            dims = {"sedan": (1.28, 2.6), "suv": (1.35, 2.7), "truck": (1.55, 3.7), "bus": (1.7, 5.2), "rider": (0.6, 1.15), "pedestrian": (0.45, 0.45)}.get(cls, (1.1, 2.2))
            self._draw_shadow(vp_bytes, obj["xw"], obj["zw"], obj["yaw"], dims[0], dims[1], (0.04, 0.05, 0.08), 0.56 * obj["fade"])
            if obj["id"] == lead_id:
                self._draw_shadow(vp_bytes, obj["xw"], obj["zw"], obj["yaw"], dims[0] * 1.25, dims[1] * 1.15, (0.12, 0.62, 1.0), 0.72, ring_mode=1.0)

        self.ctx.depth_mask = True

        # ---- 5. PBR SETUP ----
        self.prog_obj["u_vp"].write(vp_bytes)
        self.prog_obj["u_eye_pos"].value = tuple(float(v) for v in eye_w)
        self.prog_obj["u_ego_pos"].value = (float(ex), 0.0, float(ez))
        self.prog_obj["u_is_dark"].value = 0.0
        self.prog_obj["u_fog_col"].value = self.fog_col
        self.prog_obj["u_fog_start"].value = self.fog_start
        self.prog_obj["u_fog_end"].value = self.fog_end

        # Subtle architectural translucent roadside trees at real detected trunk locations
        tree_op = float(np.clip(0.55 - (eye_w[1] - 8.0) / 26.0, 0.16, 0.50))
        for tx, tz in self.scene.get("trees", []):
            if math.hypot(tx - ex, tz - ez) > 72.0 or math.hypot(tx - eye_w[0], tz - eye_w[2]) < 6.0:
                continue
            m_t = mat4_pos_yaw_scale(tx, 0.0, tz, 0.0, 0.58, 0.78, 0.58)
            self.prog_obj["u_model"].write(m_t.T.astype(np.float32).tobytes())
            self._set_obj_mat((0.40, 0.37, 0.35), metallic=0.0, roughness=0.90, clearcoat=0.0, opacity=tree_op * 1.15)
            self.asset_vaos["tree"]["trunk"].render(moderngl.TRIANGLES)
            self._set_obj_mat((0.58, 0.61, 0.59), metallic=0.0, roughness=0.86, clearcoat=0.0, opacity=tree_op * 0.52)
            self.asset_vaos["tree"]["crown"].render(moderngl.TRIANGLES)

        # ---- 6. DRAW FITTED METRIC-DEPTH 3D VEHICLES IN REAL PAINT COLORS ----
        counts = {"vehicles": 0, "riders": 0, "pedestrians": 0}
        box_dims = {
            "sedan": (1.88, 1.48, 4.65), "suv": (1.96, 1.72, 4.80),
            "truck": (2.34, 2.95, 6.40), "bus": (2.52, 3.15, 9.65),
            "rider": (0.76, 1.62, 1.85), "pedestrian": (0.58, 1.72, 0.58),
        }

        for obj in active_objs:
            if math.hypot(obj["xw"] - ex, obj["zw"] - ez) > 72.0:
                continue
            cls = obj["cls"]
            fade = float(obj["fade"])
            m = mat4_pos_yaw_scale(obj["xw"], 0.0, obj["zw"], obj["yaw"])
            self.prog_obj["u_model"].write(m.T.astype(np.float32).tobytes())

            r_c, g_c, b_c = [v / 255.0 for v in obj["rgb"]]
            paint_col = (0.78 * r_c + 0.22 * 0.88, 0.78 * g_c + 0.22 * 0.90, 0.78 * b_c + 0.22 * 0.92)

            if cls in ("sedan", "suv", "truck", "bus"):
                counts["vehicles"] += 1
                is_lead = (obj["id"] == lead_id)
                self._set_obj_mat(paint_col, metallic=0.22, roughness=0.22, clearcoat=0.82, opacity=fade)
                self.asset_vaos[cls]["body"].render(moderngl.TRIANGLES)
                self._set_obj_mat((0.14, 0.18, 0.24), metallic=0.12, roughness=0.07, clearcoat=0.95, opacity=fade)
                self.asset_vaos[cls]["glass"].render(moderngl.TRIANGLES)
                self._set_obj_mat((0.12, 0.13, 0.15), metallic=0.0, roughness=0.85, clearcoat=0.0, opacity=fade)
                self.asset_vaos[cls]["wheels"].render(moderngl.TRIANGLES)
                brk_em = (2.3, 0.14, 0.08) if obj["braking"] else (0.55, 0.04, 0.03)
                self._set_obj_mat((0.68, 0.06, 0.05), emissive=brk_em, opacity=fade)
                self.asset_vaos[cls]["taillights"].render(moderngl.TRIANGLES)

                if show_3d_boxes:
                    bw, bh, bl = box_dims[cls]
                    mw = mat4_pos_yaw_scale(obj["xw"], 0.02, obj["zw"], obj["yaw"], bw, bh, bl)
                    self.prog_wire["u_vp"].write(vp_bytes)
                    self.prog_wire["u_model"].write(mw.T.astype(np.float32).tobytes())
                    self.prog_wire["u_color"].value = (0.12, 0.68, 1.0, 0.82 * fade) if is_lead else (0.20, 0.78, 0.96, 0.30 * fade)
                    self.vao_wire.render(moderngl.LINES)

            elif cls == "rider":
                counts["riders"] += 1
                self._set_obj_mat((0.26, 0.32, 0.40), metallic=0.12, roughness=0.40, clearcoat=0.30, opacity=fade)
                self.asset_vaos["rider"]["body"].render(moderngl.TRIANGLES)
                self._set_obj_mat((0.12, 0.13, 0.15), metallic=0.0, roughness=0.85, clearcoat=0.0, opacity=fade)
                self.asset_vaos["rider"]["wheels"].render(moderngl.TRIANGLES)
                self._set_obj_mat((0.85, 0.12, 0.08), emissive=(0.9, 0.08, 0.05), opacity=fade)
                self.asset_vaos["rider"]["taillights"].render(moderngl.TRIANGLES)
                if show_3d_boxes:
                    bw, bh, bl = box_dims[cls]
                    mw = mat4_pos_yaw_scale(obj["xw"], 0.02, obj["zw"], obj["yaw"], bw, bh, bl)
                    self.prog_wire["u_vp"].write(vp_bytes)
                    self.prog_wire["u_model"].write(mw.T.astype(np.float32).tobytes())
                    self.prog_wire["u_color"].value = (1.0, 0.62, 0.14, 0.45 * fade)
                    self.vao_wire.render(moderngl.LINES)

            elif cls == "pedestrian":
                counts["pedestrians"] += 1
                self._set_obj_mat((0.24, 0.29, 0.36), metallic=0.05, roughness=0.55, clearcoat=0.15, opacity=fade)
                self.asset_vaos["pedestrian"]["body"].render(moderngl.TRIANGLES)

        # ---- 7. DRAW DETAILED PEARL WHITE EGO TESLA MODEL 3/Y ----
        blink_wave = 1.0 if (math.sin(t_sec * 2.0 * math.pi * 1.65) > -0.1) else 0.0
        bl_on = (ef["bL"] == 1 and blink_wave > 0.5)
        br_on = (ef["bR"] == 1 and blink_wave > 0.5)
        brk_on = (ef["brk"] == 1)

        for _, (lx, ly, lz, side_sign, is_front) in self.tesla["wheel_positions"].items():
            sk = "left" if side_sign > 0 else "right"
            m_w = mat4_wheel_in_world(ex, ez, psi, lx, ly, lz, delta_rad if is_front else 0.0, self.wheel_spin_rad)
            self.prog_obj["u_model"].write(m_w.T.astype(np.float32).tobytes())
            self._set_obj_mat((0.09, 0.095, 0.105), metallic=0.0, roughness=0.85, clearcoat=0.0)
            self.wheel_vaos[sk]["tire"].render(moderngl.TRIANGLES)
            self._set_obj_mat((0.26, 0.29, 0.34), metallic=0.82, roughness=0.22, clearcoat=0.65)
            self.wheel_vaos[sk]["rim"].render(moderngl.TRIANGLES)
            self._set_obj_mat((0.82, 0.12, 0.12), metallic=0.35, roughness=0.30, clearcoat=0.70)
            self.wheel_vaos[sk]["caliper"].render(moderngl.TRIANGLES)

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
        for pk, (col, met, rough, cc, em) in ego_mats.items():
            self._set_obj_mat(col, metallic=met, roughness=rough, clearcoat=cc, emissive=em)
            self.ego_vaos[pk].render(moderngl.TRIANGLES)

        self.ctx.copy_framebuffer(self.fbo_res, self.fbo_msaa)
        raw = self.fbo_res.read(components=3, alignment=1)
        img_rgb = np.frombuffer(raw, dtype=np.uint8).reshape((self.height, self.width, 3))
        return cv2.cvtColor(np.flipud(img_rgb), cv2.COLOR_RGB2BGR), counts

    def release(self):
        self.ctx.release()
