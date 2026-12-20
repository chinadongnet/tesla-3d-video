"""
Generate a clean, HUD-free, wireframe-free, ribbon-free 3D Geometry Control Video
from the metric-depth reconstructed Beijing Jiaoda East Rd 3D scene.

This serves as the exact spatial/temporal conditioning input (akin to Tesla FSD V15's
UVE latent scene representation) for generative video diffusion (`omni-1.2` / Reality View),
plus exports per-frame exact camera poses so Stage-3 crisp FSD blue path ribbons & HUD
composite pixel-accurately onto the photorealistic video!
"""

import argparse
import json
import math
import os
import subprocess
import sys

import cv2
import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT_DIR, "src"))

from real3d_mesh_renderer import Real3DMeshWorldRenderer
from fsd_renderer import mat4_pos_yaw_scale, mat4_wheel_in_world
from real3d_renderer import sample_metric_tracks_at_frame
from renderer_gl import mat4_look_at, mat4_perspective
import moderngl


def _smoothstep(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def eval_reality_view_camera(u: float, speed_mps: float, steer_deg: float):
    """Iconic Tesla FSD V15 'Reality View' elevated drone chase camera with gentle sweeping arc."""
    spd_z = min(1.0, abs(speed_mps) / 18.0) * 1.4
    steer_x = float(np.clip(-steer_deg * 0.012, -1.0, 1.0))
    # Smoothly sweeps from classic low drone chase -> elevated 3/4 GTA-V drone view -> smooth chase return
    kfs = [
        (0.00, 180.0, 22.0, 10.6, 15.5, 48.0),
        (0.28, 176.0, 25.0, 11.4, 15.0, 48.0),
        (0.55, 165.0, 33.0, 13.8, 13.0, 47.0),
        (0.80, 184.0, 27.0, 11.8, 14.5, 48.0),
        (1.00, 180.0, 23.0, 10.8, 15.5, 48.0),
    ]
    i = 0
    while i < len(kfs) - 2 and u > kfs[i + 1][0]:
        i += 1
    k0, k1 = kfs[i], kfs[i + 1]
    lt = _smoothstep((u - k0[0]) / max(1e-5, k1[0] - k0[0]))
    az = _lerp(k0[1], k1[1], lt)
    el = _lerp(k0[2], k1[2], lt)
    rad = _lerp(k0[3], k1[3], lt) + spd_z * 0.4
    tz = _lerp(k0[4], k1[4], lt) + spd_z * 0.8
    fov = _lerp(k0[5], k1[5], lt)

    az_r, el_r = math.radians(az), math.radians(el)
    eye = (
        rad * math.cos(el_r) * math.sin(az_r),
        max(2.6, rad * math.sin(el_r) + 1.0),
        rad * math.cos(el_r) * math.cos(az_r),
    )
    tgt = (steer_x * 0.4, 1.4, tz)
    return eye, tgt, fov


class CleanRealityControlRenderer(Real3DMeshWorldRenderer):
    """Subclass that omits the blue FSD path ribbon & lead target rings for pure photorealistic conditioning."""

    def render_clean_control_frame(self, ego_idx, eye_local, target_local, fov_y_deg=48.0):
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

        # 1. Ground Orthophoto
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

        # 2. Real-textured extruded building blocks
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

        # 3. Clean shadows only (NO blue target ring, NO blue path ribbon!)
        raw_objs = sample_metric_tracks_at_frame(self.scene["tracks"], ef["f"])
        active_objs, placed_vehs, placed_riders = [], [], []
        for obj in sorted(raw_objs, key=lambda o: o["id"]):
            cls = obj["cls"]
            if cls in ("sedan", "suv", "truck", "bus"):
                dx_e, dz_e = obj["xw"] - ex, obj["zw"] - ez
                xv_e, zv_e = dx_e * c - dz_e * s, dx_e * s + dz_e * c
                ego_lon = 4.65 + (2.1 if cls == "truck" else (3.6 if cls == "bus" else 0.0))
                ego_lat = 2.05 + (0.35 if cls in ("truck", "bus") else 0.0)
                if abs(xv_e) < ego_lat and abs(zv_e) < ego_lon:
                    continue
                too_close = False
                for pv in placed_vehs:
                    ddx, ddz = obj["xw"] - pv["xw"], obj["zw"] - pv["zw"]
                    cp, sp_v = math.cos(pv["yaw"]), math.sin(pv["yaw"])
                    if abs(ddx * cp - ddz * sp_v) < 1.85 and abs(ddx * sp_v + ddz * cp) < 4.25:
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

        if placed_riders:
            active_objs = [
                o for o in active_objs
                if o["cls"] != "pedestrian" or all(math.hypot(o["xw"] - pr["xw"], o["zw"] - pr["zw"]) >= 1.45 for pr in placed_riders)
            ]

        self.ctx.depth_mask = False
        self._draw_shadow(vp_bytes, ex, ez, psi, 1.38, 2.82, (0.04, 0.05, 0.08), 0.62)
        for obj in active_objs:
            if math.hypot(obj["xw"] - ex, obj["zw"] - ez) > 72.0:
                continue
            cls = obj["cls"]
            dims = {"sedan": (1.28, 2.6), "suv": (1.35, 2.7), "truck": (1.55, 3.7), "bus": (1.7, 5.2), "rider": (0.6, 1.15), "pedestrian": (0.45, 0.45)}.get(cls, (1.1, 2.2))
            self._draw_shadow(vp_bytes, obj["xw"], obj["zw"], obj["yaw"], dims[0], dims[1], (0.04, 0.05, 0.08), 0.56 * obj["fade"])
        self.ctx.depth_mask = True

        # 4. PBR Setup
        self.prog_obj["u_vp"].write(vp_bytes)
        self.prog_obj["u_eye_pos"].value = tuple(float(v) for v in eye_w)
        self.prog_obj["u_ego_pos"].value = (float(ex), 0.0, float(ez))
        self.prog_obj["u_is_dark"].value = 0.0
        self.prog_obj["u_fog_col"].value = self.fog_col
        self.prog_obj["u_fog_start"].value = self.fog_start
        self.prog_obj["u_fog_end"].value = self.fog_end

        # Solid-looking tree markers (guide video diffusion where real Beijing winter trees stand!)
        for tx, tz in self.scene.get("trees", []):
            if math.hypot(tx - ex, tz - ez) > 72.0 or math.hypot(tx - eye_w[0], tz - eye_w[2]) < 6.0:
                continue
            m_t = mat4_pos_yaw_scale(tx, 0.0, tz, 0.0, 0.65, 0.85, 0.65)
            self.prog_obj["u_model"].write(m_t.T.astype(np.float32).tobytes())
            self._set_obj_mat((0.32, 0.29, 0.26), metallic=0.0, roughness=0.92, clearcoat=0.0, opacity=0.88)
            self.asset_vaos["tree"]["trunk"].render(moderngl.TRIANGLES)
            self._set_obj_mat((0.46, 0.47, 0.43), metallic=0.0, roughness=0.90, clearcoat=0.0, opacity=0.58)
            self.asset_vaos["tree"]["crown"].render(moderngl.TRIANGLES)

        # 5. Vehicles & VRUs (NO wireframe boxes!)
        for obj in active_objs:
            if math.hypot(obj["xw"] - ex, obj["zw"] - ez) > 72.0:
                continue
            cls = obj["cls"]
            fade = float(obj["fade"])
            m = mat4_pos_yaw_scale(obj["xw"], 0.0, obj["zw"], obj["yaw"])
            self.prog_obj["u_model"].write(m.T.astype(np.float32).tobytes())
            r_c, g_c, b_c = [v / 255.0 for v in obj["rgb"]]
            paint_col = (0.85 * r_c + 0.15 * 0.88, 0.85 * g_c + 0.15 * 0.90, 0.85 * b_c + 0.15 * 0.92)
            if cls in ("sedan", "suv", "truck", "bus"):
                self._set_obj_mat(paint_col, metallic=0.28, roughness=0.20, clearcoat=0.88, opacity=fade)
                self.asset_vaos[cls]["body"].render(moderngl.TRIANGLES)
                self._set_obj_mat((0.12, 0.15, 0.20), metallic=0.12, roughness=0.07, clearcoat=0.95, opacity=fade)
                self.asset_vaos[cls]["glass"].render(moderngl.TRIANGLES)
                self._set_obj_mat((0.10, 0.11, 0.13), metallic=0.0, roughness=0.85, clearcoat=0.0, opacity=fade)
                self.asset_vaos[cls]["wheels"].render(moderngl.TRIANGLES)
                brk_em = (2.3, 0.14, 0.08) if obj["braking"] else (0.55, 0.04, 0.03)
                self._set_obj_mat((0.68, 0.06, 0.05), emissive=brk_em, opacity=fade)
                self.asset_vaos[cls]["taillights"].render(moderngl.TRIANGLES)
            elif cls == "rider":
                self._set_obj_mat((0.22, 0.26, 0.34), metallic=0.10, roughness=0.45, clearcoat=0.20, opacity=fade)
                self.asset_vaos["rider"]["body"].render(moderngl.TRIANGLES)
                self._set_obj_mat((0.10, 0.11, 0.13), metallic=0.0, roughness=0.85, clearcoat=0.0, opacity=fade)
                self.asset_vaos["rider"]["wheels"].render(moderngl.TRIANGLES)
                self._set_obj_mat((0.85, 0.12, 0.08), emissive=(0.9, 0.08, 0.05), opacity=fade)
                self.asset_vaos["rider"]["taillights"].render(moderngl.TRIANGLES)
            elif cls == "pedestrian":
                self._set_obj_mat((0.24, 0.27, 0.32), metallic=0.04, roughness=0.60, clearcoat=0.10, opacity=fade)
                self.asset_vaos["pedestrian"]["body"].render(moderngl.TRIANGLES)

        # 6. Pearl White Ego Tesla Model 3/Y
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
        return cv2.cvtColor(np.flipud(img_rgb), cv2.COLOR_RGB2BGR), eye_w, tgt_w, fov_y_deg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene-json", default=os.path.join(ROOT_DIR, "output", "real3d_city_jiaoda_mesh_scene.json"))
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--start-offset-sec", type=float, default=0.0)
    ap.add_argument("--duration-sec", type=float, default=10.0)
    ap.add_argument("--out-fps", type=int, default=24)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    with open(args.scene_json, "r", encoding="utf-8") as f:
        scene = json.load(f)

    fps_src = float(scene["meta"]["fps"])
    ego_frames = scene["ego_frames"]
    n_out = int(round(args.duration_sec * args.out_fps))
    asset_dir = os.path.dirname(os.path.abspath(args.scene_json))
    out_mp4 = os.path.join(args.out_dir, "control_10s_720p.mp4")

    renderer = CleanRealityControlRenderer(scene, asset_dir=asset_dir, width=args.width, height=args.height, samples=4)
    cmd = [
        "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{args.width}x{args.height}", "-pix_fmt", "bgr24",
        "-r", str(args.out_fps), "-i", "-",
        "-c:v", "libx264", "-preset", "fast", "-crf", "16",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", out_mp4,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    traj = []
    try:
        for k in range(n_out):
            t_rel = args.start_offset_sec + k / float(args.out_fps)
            ego_idx = min(len(ego_frames) - 1, max(0, int(round(t_rel * fps_src))))
            u = k / max(1, n_out - 1)
            ef = ego_frames[ego_idx]
            eye_l, tgt_l, fov = eval_reality_view_camera(u, ef["v"], ef["steer"])
            img, eye_w, tgt_w, fov_d = renderer.render_clean_control_frame(ego_idx, eye_l, tgt_l, fov_y_deg=fov)
            proc.stdin.write(img.tobytes())
            if k == 0:
                cv2.imwrite(os.path.join(args.out_dir, "control_frame0.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 94])
            elif k == n_out // 2:
                cv2.imwrite(os.path.join(args.out_dir, "control_frame_mid.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 94])
            traj.append({
                "k": k, "t": round(k / float(args.out_fps), 4),
                "ego_idx": ego_idx, "f": ef["f"],
                "eye_l": [round(float(x), 4) for x in eye_l],
                "tgt_l": [round(float(x), 4) for x in tgt_l],
                "fov": round(float(fov_d), 3),
            })
    finally:
        if proc.stdin:
            proc.stdin.close()
        err = proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else ""
        ret = proc.wait()
        renderer.release()
    if ret != 0:
        raise RuntimeError(f"FFmpeg failed ({ret}): {err[-1000:]}")

    with open(os.path.join(args.out_dir, "camera_traj_10s.json"), "w", encoding="utf-8") as f:
        json.dump(traj, f, separators=(",", ":"))
    print(f"CONTROL_VIDEO_OK: {out_mp4} ({os.path.getsize(out_mp4)/(1024*1024):.1f} MB, {n_out} frames @ {args.out_fps}fps)")


if __name__ == "__main__":
    main()
