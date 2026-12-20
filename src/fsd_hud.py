"""
Authentic Tesla FSD 15 Full-Screen Touchscreen HUD Overlay (Light & Dark Themes).

Matches Tesla's signature minimalist full-screen driving visualization UI:
  - Top-left: Big speed readout (km/h), P R N D gear bar, iconic rotating Tesla Blue
    FSD steering wheel icon, live turn signal arrows, brake bar, and floating Nav card
  - Bottom-left: Live 2D Top-Down Mini-Map showing the road trajectory & nearby 3D objects
  - Top-right (optional): Sleek 4-Camera synchronized real-video PIP card for 1-to-1 verification
"""

import math
import os
from typing import Dict, List, Optional
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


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


GEAR_MAP = {0: "P", 1: "D", 2: "R", 3: "N"}


class TeslaFSD15HUD:
    def __init__(self, width: int = 1920, height: int = 1080, theme: str = "light"):
        self.w = width
        self.h = height
        self.theme = theme
        self.is_dark = (theme == "dark")
        s = height / 1080.0
        self.s = s

        self.f_speed = _load_font(int(76 * s), bold=True)
        self.f_unit = _load_font(int(17 * s), bold=False)
        self.f_gear = _load_font(int(21 * s), bold=True)
        self.f_street = _load_font(int(21 * s), bold=True)
        self.f_sub = _load_font(int(14 * s), bold=False)
        self.f_badge = _load_font(int(13 * s), bold=True)
        self.f_tiny = _load_font(int(12 * s), bold=True)

    def _frosted_card(self, frame_bgr: np.ndarray, x0: int, y0: int, x1: int, y1: int, radius: int = 18):
        x0 = max(0, x0); y0 = max(0, y0); x1 = min(self.w, x1); y1 = min(self.h, y1)
        roi = frame_bgr[y0:y1, x0:x1]
        if roi.size == 0:
            return
        blurred = cv2.GaussianBlur(roi, (0, 0), sigmaX=9.0)
        if self.is_dark:
            tint = np.array([26, 22, 18], dtype=np.float32)  # BGR dark slate
            alpha = 0.62
            border = (78, 70, 62)
        else:
            tint = np.array([255, 253, 251], dtype=np.float32)  # BGR frosted white
            alpha = 0.68
            border = (218, 212, 206)

        glass = (blurred.astype(np.float32) * (1.0 - alpha) + tint * alpha).astype(np.uint8)
        hr, wr = roi.shape[:2]
        mask = np.zeros((hr, wr), dtype=np.uint8)
        r = min(radius, hr // 2, wr // 2)
        cv2.rectangle(mask, (r, 0), (wr - r, hr), 255, -1)
        cv2.rectangle(mask, (0, r), (wr, hr - r), 255, -1)
        for cx, cy in ((r, r), (wr - r, r), (r, hr - r), (wr - r, hr - r)):
            cv2.circle(mask, (cx, cy), r, 255, -1)

        frame_bgr[y0:y1, x0:x1] = np.where((mask > 0)[:, :, None], glass, roi)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(frame_bgr[y0:y1, x0:x1], contours, -1, border, 1, cv2.LINE_AA)

    def _draw_fsd_wheel_icon(self, draw: ImageDraw.ImageDraw, cx: int, cy: int, rad: int, angle_deg: float):
        # Iconic Tesla FSD Blue circular wheel badge
        blue = (34, 138, 255, 255)
        white = (255, 255, 255, 255)
        draw.ellipse((cx - rad, cy - rad, cx + rad, cy + rad), fill=blue)
        ir = int(rad * 0.72)
        draw.ellipse((cx - ir, cy - ir, cx + ir, cy + ir), outline=white, width=max(2, int(3.0 * self.s)))
        hr = int(rad * 0.22)
        draw.ellipse((cx - hr, cy - hr, cx + hr, cy + hr), fill=white)
        a0 = math.radians(angle_deg)
        for base_a in (0.0, math.pi, math.pi * 0.5):
            th = a0 + base_a
            x2 = cx + math.cos(th) * (ir - 1)
            y2 = cy + math.sin(th) * (ir - 1)
            draw.line((cx, cy, x2, y2), fill=white, width=max(2, int(2.6 * self.s)))

    def _draw_minimap(self, draw: ImageDraw.ImageDraw, x0: int, y0: int, size: int, ef: dict, spine: List, active_objs: List[dict]):
        """Draw sleek Tesla-style 2D top-down world mini-map showing road & nearby objects."""
        cx = x0 + size // 2
        cy = y0 + int(size * 0.65)
        ex, ez, psi = ef["ex"], ef["ez"], ef["psi"]
        c, sn = math.cos(psi), math.sin(psi)
        scale = size / 92.0  # ~92m span

        def w2m(xw, zw):
            dx, dz = xw - ex, zw - ez
            xv = dx * c - dz * sn
            zv = dx * sn + dz * c
            # +X is left -> smaller screen x; +Z is forward -> smaller screen y
            mx = cx - xv * scale
            my = cy - zv * scale
            return mx, my

        # Road polyline on minimap
        road_col = (72, 86, 108, 210) if self.is_dark else (165, 174, 188, 220)
        pts = []
        for sp in spine:
            mx, my = w2m(sp[0], sp[1])
            if x0 - 20 <= mx <= x0 + size + 20 and y0 - 20 <= my <= y0 + size + 20:
                pts.append((mx, my))
        if len(pts) >= 2:
            draw.line(pts, fill=road_col, width=max(8, int(13 * self.s)), joint="curve")
            # Active blue FSD route line down the road center
            draw.line(pts, fill=(38, 145, 255, 220), width=max(2, int(3.5 * self.s)), joint="curve")

        # Nearby detected 3D vehicles & VRUs on minimap
        for obj in active_objs:
            mx, my = w2m(obj["xw"], obj["zw"])
            if not (x0 + 8 <= mx <= x0 + size - 8 and y0 + 8 <= my <= y0 + size - 8):
                continue
            cls = obj["cls"]
            if cls in ("sedan", "suv", "truck", "bus"):
                r = int(4.0 * self.s)
                col = (210, 220, 235, 235) if self.is_dark else (86, 98, 118, 230)
                draw.ellipse((mx - r, my - r, mx + r, my + r), fill=col)
            elif cls in ("rider", "pedestrian"):
                r = int(2.8 * self.s)
                draw.ellipse((mx - r, my - r, mx + r, my + r), fill=(255, 145, 45, 230))

        # Ego Tesla navigation chevron at (cx, cy)
        r_e = int(9.0 * self.s)
        draw.polygon(
            [(cx, cy - r_e), (cx - r_e * 0.72, cy + r_e * 0.75), (cx, cy + r_e * 0.35), (cx + r_e * 0.72, cy + r_e * 0.75)],
            fill=(28, 134, 255, 255),
            outline=(255, 255, 255, 255),
        )

    def composite(
        self,
        frame_bgr: np.ndarray,
        ef: dict,
        meta: dict,
        mode_label: str,
        counts: dict,
        spine: List,
        active_objs: List[dict],
        raw_frames: Optional[Dict[str, np.ndarray]] = None,
        show_pip: bool = True,
    ) -> np.ndarray:
        s = self.s
        pad = int(28 * s)

        # ---- 1. Frosted Glass Cards ----
        # Top-left Tesla FSD cluster card
        cl_w, cl_h = int(356 * s), int(152 * s)
        self._frosted_card(frame_bgr, pad, pad, pad + cl_w, pad + cl_h, radius=int(20 * s))

        # Navigation & Perception card below cluster
        nav_y0 = pad + cl_h + int(12 * s)
        nav_h = int(84 * s)
        self._frosted_card(frame_bgr, pad, nav_y0, pad + cl_w, nav_y0 + nav_h, radius=int(18 * s))

        # Bottom-left 2D World Mini-Map card
        mm_sz = int(196 * s)
        mm_y0 = self.h - pad - mm_sz
        self._frosted_card(frame_bgr, pad, mm_y0, pad + mm_sz, mm_y0 + mm_sz, radius=int(20 * s))

        # Top-right 4-Camera Real Feed Verification PIP
        pip_rect = None
        if show_pip and raw_frames is not None:
            tw, th = int(172 * s), int(116 * s)
            gap = int(6 * s)
            pp = int(10 * s)
            hdr = int(26 * s)
            bw = tw * 2 + gap + pp * 2
            bh = th * 2 + gap + pp * 2 + hdr
            px0 = self.w - pad - bw
            py0 = pad
            self._frosted_card(frame_bgr, px0, py0, px0 + bw, py0 + bh, radius=int(18 * s))
            pip_rect = (px0, py0, bw, bh)

            for cam_k, lbl, ci, ri in (("front", "FRONT", 0, 0), ("back", "BACK", 1, 0), ("left_repeater", "LEFT", 0, 1), ("right_repeater", "RIGHT", 1, 1)):
                if cam_k not in raw_frames:
                    continue
                tx = px0 + pp + ci * (tw + gap)
                ty = py0 + pp + hdr + ri * (th + gap)
                thumb = cv2.resize(raw_frames[cam_k], (tw, th), interpolation=cv2.INTER_AREA)
                frame_bgr[ty : ty + th, tx : tx + tw] = thumb
                cv2.rectangle(frame_bgr, (tx, ty), (tx + tw - 1, ty + th - 1), (110, 118, 130) if self.is_dark else (185, 192, 202), 1)
                cv2.rectangle(frame_bgr, (tx + 4, ty + 4), (tx + int(54 * s), ty + int(20 * s)), (18, 22, 28), -1)
                cv2.putText(frame_bgr, lbl, (tx + 8, ty + int(16 * s)), cv2.FONT_HERSHEY_SIMPLEX, 0.38 * s, (230, 238, 248), 1, cv2.LINE_AA)

        # ---- 2. Crisp Vector Typography & Icons via Pillow ----
        ov = Image.new("RGBA", (self.w, self.h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(ov)

        txt_main = (242, 246, 252, 255) if self.is_dark else (28, 34, 46, 255)
        txt_dim  = (145, 158, 178, 230) if self.is_dark else (112, 122, 138, 235)
        txt_muted = (85, 96, 112, 190) if self.is_dark else (175, 182, 194, 210)
        tesla_blue = (34, 138, 255, 255)

        # Speed & km/h
        spd = int(round(abs(ef["v"]) * 3.6))
        draw.text((pad + int(22 * s), pad + int(12 * s)), f"{spd}", font=self.f_speed, fill=txt_main)
        draw.text((pad + int(26 * s), pad + int(102 * s)), "km/h", font=self.f_unit, fill=txt_dim)

        # Gear strip (P R N D)
        active_g = GEAR_MAP.get(ef["gear"], "D")
        gx0 = pad + int(146 * s)
        gy0 = pad + int(22 * s)
        for gi, gch in enumerate(("P", "R", "N", "D")):
            col = tesla_blue if gch == active_g else txt_muted
            if gch == "R" and active_g == "R":
                col = (240, 145, 25, 255)
            draw.text((gx0 + gi * int(26 * s), gy0), gch, font=self.f_gear, fill=col)

        # Iconic Tesla Blue FSD Wheel icon (rotates live with steering!)
        self._draw_fsd_wheel_icon(draw, pad + cl_w - int(46 * s), pad + int(92 * s), int(26 * s), ef["steer"])

        # Live Turn Signals + Brake bar
        blink_on = math.sin(ef["t"] * 2.0 * math.pi * 1.65) > -0.1
        l_col = (24, 200, 96, 255) if (ef["bL"] and blink_on) else txt_muted
        r_col = (24, 200, 96, 255) if (ef["bR"] and blink_on) else txt_muted
        ay = pad + int(76 * s)
        draw.polygon([(gx0 + 2 * s, ay + 9 * s), (gx0 + 18 * s, ay), (gx0 + 18 * s, ay + 18 * s)], fill=l_col)
        draw.polygon([(gx0 + 62 * s, ay + 9 * s), (gx0 + 46 * s, ay), (gx0 + 46 * s, ay + 18 * s)], fill=r_col)

        # FSD status tag / Brake pill
        if ef["brk"]:
            draw.rounded_rectangle((gx0, pad + int(112 * s), gx0 + int(80 * s), pad + int(134 * s)), radius=6, fill=(225, 48, 48, 235))
            draw.text((gx0 + int(15 * s), pad + int(115 * s)), "BRAKE", font=self.f_tiny, fill=(255, 255, 255, 255))
        else:
            draw.text((gx0, pad + int(112 * s)), f"FSD 15 · {ef['steer']:+.0f}°", font=self.f_badge, fill=tesla_blue)

        # ---- Navigation / Street Card ----
        city = meta.get("city", "")
        street = meta.get("street", "")
        title_loc = f"{city} · {street}" if (city and street) else (street or city or "Tesla 3D World Map")
        # Blue nav arrow icon
        nx = pad + int(26 * s)
        ny = nav_y0 + int(24 * s)
        draw.polygon([(nx, ny - 9 * s), (nx + 10 * s, ny + 7 * s), (nx, ny + 3 * s), (nx - 10 * s, ny + 7 * s)], fill=tesla_blue)
        draw.text((pad + int(48 * s), nav_y0 + int(12 * s)), title_loc, font=self.f_street, fill=txt_main)
        det_line = f"{mode_label}  ·  车 {counts.get('vehicles', 0)}  骑 {counts.get('riders', 0)}  人 {counts.get('pedestrians', 0)}"
        draw.text((pad + int(48 * s), nav_y0 + int(46 * s)), det_line, font=self.f_sub, fill=txt_dim)

        # ---- Bottom-Left 2D World Mini-Map (clipped cleanly inside rounded card!) ----
        mm_layer = Image.new("RGBA", (mm_sz, mm_sz), (0, 0, 0, 0))
        mm_draw = ImageDraw.Draw(mm_layer)
        self._draw_minimap(mm_draw, int(8 * s), int(8 * s), mm_sz - int(16 * s), ef, spine, active_objs)
        pill_bg = (18, 22, 30, 200) if self.is_dark else (255, 255, 255, 215)
        mm_draw.rounded_rectangle((int(10 * s), int(8 * s), int(112 * s), int(27 * s)), radius=int(7 * s), fill=pill_bg)
        mm_draw.text((int(16 * s), int(10 * s)), "3D WORLD MAP", font=self.f_tiny, fill=txt_dim)
        mm_mask = Image.new("L", (mm_sz, mm_sz), 0)
        ImageDraw.Draw(mm_mask).rounded_rectangle((2, 2, mm_sz - 3, mm_sz - 3), radius=int(18 * s), fill=255)
        ov.paste(mm_layer, (pad, mm_y0), mm_mask)

        # ---- Top-Right PIP Header ----
        if pip_rect is not None:
            px0, py0, bw, _ = pip_rect
            draw.text((px0 + int(14 * s), py0 + int(9 * s)), "TESLACAM 4-CAM SYNC", font=self.f_tiny, fill=txt_dim)

        # Composite RGBA overlay onto frame_bgr
        ov_np = np.array(ov, dtype=np.uint8)
        a = ov_np[:, :, 3:4].astype(np.float32) / 255.0
        bgr = ov_np[:, :, [2, 1, 0]].astype(np.float32)
        out = frame_bgr.astype(np.float32) * (1.0 - a) + bgr * a
        return np.clip(out, 0, 255).astype(np.uint8)
