"""
Tesla-Style Glassmorphism HUD & 4-Camera PIP Compositor.

Renders crisp anti-aliased automotive telemetry HUD using Pillow + OpenCV:
  - Top-left: TESLA 3D SURROUND VIEW header, live mode pill, clip timestamp & location
  - Bottom-left: Speed (km/h), PRND gear strip, rotating steering wheel icon,
    blinking L/R turn signal arrows, brake indicator
  - Top-right (optional): Synchronized 4-Camera Raw Feed PIP strip (Front/Back/L/R)
"""

import math
import os
from typing import Dict, Optional
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from sei_parser import TelemetryFrame


def _load_font(size: int, bold: bool = False):
    candidates = [
        r"C:\Windows\Fonts\msyhbd.ttc" if bold else r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\segoeuib.ttf" if bold else r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\arialbd.ttf" if bold else r"C:\Windows\Fonts\arial.ttf",
    ]
    for p in candidates:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


class TeslaHUD:
    def __init__(self, width: int = 1920, height: int = 1080):
        self.w = width
        self.h = height
        s = height / 1080.0
        self.s = s
        self.font_title = _load_font(int(22 * s), bold=True)
        self.font_sub = _load_font(int(15 * s), bold=False)
        self.font_badge = _load_font(int(14 * s), bold=True)
        self.font_speed = _load_font(int(58 * s), bold=True)
        self.font_unit = _load_font(int(16 * s), bold=False)
        self.font_gear = _load_font(int(22 * s), bold=True)
        self.font_small = _load_font(int(13 * s), bold=True)

    def _draw_rounded_panel(self, frame_bgr: np.ndarray, x0: int, y0: int, x1: int, y1: int, radius: int = 16, alpha: float = 0.52):
        """Fast frosted dark glass panel on BGR frame."""
        x0 = max(0, x0); y0 = max(0, y0); x1 = min(self.w, x1); y1 = min(self.h, y1)
        roi = frame_bgr[y0:y1, x0:x1]
        if roi.size == 0:
            return
        # Subtle blur + dark tint
        blurred = cv2.GaussianBlur(roi, (0, 0), sigmaX=7.0)
        dark = (blurred.astype(np.float32) * (1.0 - alpha) + np.array([16, 18, 22], dtype=np.float32) * alpha).astype(np.uint8)

        # Rounded mask
        h_r, w_r = roi.shape[:2]
        mask = np.zeros((h_r, w_r), dtype=np.uint8)
        r = min(radius, h_r // 2, w_r // 2)
        cv2.rectangle(mask, (r, 0), (w_r - r, h_r), 255, -1)
        cv2.rectangle(mask, (0, r), (w_r, h_r - r), 255, -1)
        for cx, cy in ((r, r), (w_r - r, r), (r, h_r - r), (w_r - r, h_r - r)):
            cv2.circle(mask, (cx, cy), r, 255, -1)

        m_f = (mask > 0)[:, :, None]
        frame_bgr[y0:y1, x0:x1] = np.where(m_f, dark, roi)

        # Crisp 1px specular border
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(frame_bgr[y0:y1, x0:x1], contours, -1, (90, 96, 110), 1, cv2.LINE_AA)

    def _draw_steering_wheel(self, draw: ImageDraw.ImageDraw, cx: int, cy: int, rad: int, angle_deg: float):
        # Outer rim
        draw.ellipse((cx - rad, cy - rad, cx + rad, cy + rad), outline=(225, 232, 240, 235), width=max(3, int(4 * self.s)))
        # Inner hub
        hr = int(rad * 0.30)
        draw.ellipse((cx - hr, cy - hr, cx + hr, cy + hr), fill=(48, 54, 66, 245), outline=(170, 182, 198, 220), width=2)
        # 3 spokes rotated by angle_deg (clockwise positive = right turn)
        a0 = math.radians(angle_deg)
        for base_a in (0.0, math.pi, math.pi * 0.5):
            th = a0 + base_a
            x1 = cx + math.cos(th) * (hr - 1)
            y1 = cy + math.sin(th) * (hr - 1)
            x2 = cx + math.cos(th) * (rad - 2)
            y2 = cy + math.sin(th) * (rad - 2)
            draw.line((x1, y1, x2, y2), fill=(210, 220, 232, 235), width=max(3, int(3.5 * self.s)))
        # Top center cyan tick marker so wheel rotation is immediately legible!
        th_top = a0 - math.pi * 0.5
        tx1 = cx + math.cos(th_top) * (rad - 5)
        ty1 = cy + math.sin(th_top) * (rad - 5)
        tx2 = cx + math.cos(th_top) * (rad + 2)
        ty2 = cy + math.sin(th_top) * (rad + 2)
        draw.line((tx1, ty1, tx2, ty2), fill=(64, 210, 255, 255), width=max(3, int(4 * self.s)))

    def composite(
        self,
        frame_bgr: np.ndarray,
        tel: TelemetryFrame,
        mode_label: str,
        time_sec: float,
        meta_text: str = "",
        raw_frames: Optional[Dict[str, np.ndarray]] = None,
        show_pip: bool = True,
    ) -> np.ndarray:
        s = self.s
        pad = int(28 * s)

        # 1. Frosted glass panels (fast OpenCV)
        # Top-left header card
        tl_w, tl_h = int(410 * s), int(84 * s)
        self._draw_rounded_panel(frame_bgr, pad, pad, pad + tl_w, pad + tl_h, radius=int(14 * s), alpha=0.56)

        # Bottom-left instrument cluster card
        bl_w, bl_h = int(385 * s), int(136 * s)
        bl_y0 = self.h - pad - bl_h
        self._draw_rounded_panel(frame_bgr, pad, bl_y0, pad + bl_w, bl_y0 + bl_h, radius=int(16 * s), alpha=0.58)

        # Top-right 4-Camera Raw Feed PIP strip (2x2 compact comparison card)
        pip_rect = None
        if show_pip and raw_frames is not None:
            tw, th = int(172 * s), int(116 * s)
            gap = int(6 * s)
            p_pad = int(10 * s)
            hdr_h = int(26 * s)
            box_w = tw * 2 + gap + p_pad * 2
            box_h = th * 2 + gap + p_pad * 2 + hdr_h
            px0 = self.w - pad - box_w
            py0 = pad
            self._draw_rounded_panel(frame_bgr, px0, py0, px0 + box_w, py0 + box_h, radius=int(14 * s), alpha=0.60)
            pip_rect = (px0, py0, box_w, box_h)

            order = [
                ("front", "FRONT", 0, 0),
                ("back", "BACK", 1, 0),
                ("left_repeater", "LEFT", 0, 1),
                ("right_repeater", "RIGHT", 1, 1),
            ]
            for cam_k, lbl, col_i, row_i in order:
                if cam_k not in raw_frames:
                    continue
                tx = px0 + p_pad + col_i * (tw + gap)
                ty = py0 + p_pad + hdr_h + row_i * (th + gap)
                thumb = cv2.resize(raw_frames[cam_k], (tw, th), interpolation=cv2.INTER_AREA)
                frame_bgr[ty : ty + th, tx : tx + tw] = thumb
                cv2.rectangle(frame_bgr, (tx, ty), (tx + tw - 1, ty + th - 1), (85, 95, 110), 1)
                # Label pill inside thumb
                cv2.rectangle(frame_bgr, (tx + 4, ty + 4), (tx + int(56 * s), ty + int(20 * s)), (15, 18, 24), -1)
                cv2.putText(frame_bgr, lbl, (tx + 8, ty + int(16 * s)), cv2.FONT_HERSHEY_SIMPLEX, 0.38 * s, (215, 228, 240), 1, cv2.LINE_AA)

        # 2. Vector text & icons via Pillow RGBA overlay (crisp CJK + typography)
        overlay = Image.new("RGBA", (self.w, self.h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)

        # -- Top-left header text --
        # Accent cyan vertical bar
        draw.rounded_rectangle(
            (pad + int(14 * s), pad + int(16 * s), pad + int(19 * s), pad + tl_h - int(16 * s)),
            radius=3,
            fill=(56, 206, 255, 255),
        )
        draw.text((pad + int(30 * s), pad + int(14 * s)), "TESLA 3D SURROUND VIEW", font=self.font_title, fill=(242, 246, 252, 255))
        sub_str = meta_text if meta_text else "4-Cam 360° Bowl + SEI Ego-Motion BEV"
        draw.text((pad + int(30 * s), pad + int(47 * s)), sub_str, font=self.font_sub, fill=(175, 188, 205, 235))

        # Mode pill right below top-left card
        pill_y = pad + tl_h + int(10 * s)
        pill_txt = f"●  {mode_label}"
        bbox = draw.textbbox((0, 0), pill_txt, font=self.font_badge)
        pw = (bbox[2] - bbox[0]) + int(28 * s)
        ph = int(30 * s)
        draw.rounded_rectangle((pad, pill_y, pad + pw, pill_y + ph), radius=int(15 * s), fill=(16, 22, 30, 175), outline=(64, 205, 255, 190), width=1)
        draw.text((pad + int(13 * s), pill_y + int(6 * s)), pill_txt, font=self.font_badge, fill=(115, 225, 255, 255))

        # PIP header title
        if pip_rect is not None:
            px0, py0, box_w, _ = pip_rect
            draw.text((px0 + int(12 * s), py0 + int(9 * s)), "RAW 4-CAM INPUT (HW3)", font=self.font_small, fill=(190, 205, 222, 235))

        # -- Bottom-left Telemetry Cluster --
        # Speed
        spd_str = f"{int(round(tel.speed_kmh))}"
        draw.text((pad + int(22 * s), bl_y0 + int(16 * s)), spd_str, font=self.font_speed, fill=(248, 251, 255, 255))
        draw.text((pad + int(26 * s), bl_y0 + int(84 * s)), "km/h", font=self.font_unit, fill=(155, 168, 186, 225))

        # Gear strip (P R N D)
        gx = pad + int(134 * s)
        gy = bl_y0 + int(22 * s)
        active_g = tel.gear_str
        for gi, g_ch in enumerate(("P", "R", "N", "D")):
            col = (64, 212, 255, 255) if g_ch == active_g else (105, 115, 130, 180)
            if g_ch == "R" and active_g == "R":
                col = (255, 185, 55, 255)
            draw.text((gx + gi * int(27 * s), gy), g_ch, font=self.font_gear, fill=col)

        # Blinking turn signals + brake pill
        blink_on = math.sin(time_sec * 2.0 * math.pi * 1.65) > -0.1
        l_col = (50, 235, 120, 255) if (tel.blinker_left and blink_on) else (80, 90, 105, 130)
        r_col = (50, 235, 120, 255) if (tel.blinker_right and blink_on) else (80, 90, 105, 130)
        by = bl_y0 + int(62 * s)
        # Left arrow triangle
        lx = gx + int(6 * s)
        draw.polygon([(lx, by + 10 * s), (lx + 16 * s, by), (lx + 16 * s, by + 20 * s)], fill=l_col)
        # Right arrow triangle
        rx = gx + int(88 * s)
        draw.polygon([(rx + 16 * s, by + 10 * s), (rx, by), (rx, by + 20 * s)], fill=r_col)

        # Brake badge
        if tel.brake_applied:
            draw.rounded_rectangle(
                (gx, bl_y0 + int(94 * s), gx + int(98 * s), bl_y0 + int(118 * s)),
                radius=6,
                fill=(220, 42, 42, 220),
            )
            draw.text((gx + int(20 * s), bl_y0 + int(97 * s)), "BRAKE", font=self.font_badge, fill=(255, 255, 255, 255))
        else:
            steer_txt = f"STEER {tel.steering_deg:+.0f}°"
            draw.text((gx, bl_y0 + int(97 * s)), steer_txt, font=self.font_small, fill=(165, 178, 195, 220))

        # Rotating Steering Wheel icon on right side of cluster card
        sw_cx = pad + bl_w - int(58 * s)
        sw_cy = bl_y0 + int(68 * s)
        self._draw_steering_wheel(draw, sw_cx, sw_cy, int(36 * s), tel.steering_deg)

        # Alpha-blend RGBA overlay onto frame_bgr
        ov_np = np.array(overlay, dtype=np.uint8)
        ov_alpha = ov_np[:, :, 3:4].astype(np.float32) / 255.0
        ov_bgr = ov_np[:, :, [2, 1, 0]].astype(np.float32)
        out = frame_bgr.astype(np.float32) * (1.0 - ov_alpha) + ov_bgr * ov_alpha
        return np.clip(out, 0, 255).astype(np.uint8)
