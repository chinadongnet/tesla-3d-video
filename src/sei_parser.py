"""
Tesla Dashcam SEI Protobuf Telemetry Parser & 4-Camera Synchronized Video Loader.

Extracts per-frame vehicle telemetry embedded in TeslaCam H.264 MP4 SEI NALUs
(firmware 2025.44+ dashcam.proto format):
  - gear_state (0=P, 1=D, 2=R, 3=N)
  - frame_seq_no (hardware shutter sequence counter)
  - vehicle_speed_mps (signed m/s)
  - accelerator_pedal_position (%)
  - steering_wheel_angle (degrees, + = clockwise / right turn)
  - blinker_on_left / blinker_on_right (bool)
  - brake_applied (bool)
  - autopilot_state (0=NONE, 1=SELF_DRIVING, 2=AUTOSTEER, 3=TACC)
  - linear_acceleration_mps2_{x,y,z}
"""

from dataclasses import dataclass
import glob
import json
import os
import struct
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np


GEAR_NAMES = {0: "P", 1: "D", 2: "R", 3: "N"}
AUTOPILOT_NAMES = {0: "MANUAL", 1: "FSD", 2: "AUTOSTEER", 3: "TACC"}


@dataclass
class TelemetryFrame:
    frame_idx: int
    time_sec: float
    frame_seq_no: int = 0
    gear: int = 1
    speed_mps: float = 0.0
    accel_pedal: float = 0.0
    steering_deg: float = 0.0
    blinker_left: bool = False
    blinker_right: bool = False
    brake_applied: bool = False
    autopilot_state: int = 0
    accel_x: float = 0.0
    accel_y: float = 0.0
    accel_z: float = 0.0

    @property
    def speed_kmh(self) -> float:
        return abs(self.speed_mps) * 3.6

    @property
    def gear_str(self) -> str:
        return GEAR_NAMES.get(self.gear, "D")


def _read_varint(buf: bytes, i: int) -> Tuple[int, int]:
    val = 0
    shift = 0
    n = len(buf)
    while i < n:
        b = buf[i]
        i += 1
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            break
        shift += 7
    return val, i


def _strip_epb(b: bytes) -> bytes:
    """Remove H.264 emulation prevention bytes (0x00 0x00 0x03 -> 0x00 0x00)."""
    if b"\x00\x00\x03" not in b:
        return b
    out = bytearray()
    z = 0
    for x in b:
        if z == 2 and x == 3:
            z = 0
            continue
        out.append(x)
        z = z + 1 if x == 0 else 0
    return bytes(out)


def parse_mp4_sei(mp4_path: str, fps: float = 36.0) -> List[TelemetryFrame]:
    """Parse all Tesla SEI telemetry records from an MP4 file's mdat box."""
    with open(mp4_path, "rb") as f:
        data = f.read()

    # Walk top-level MP4 boxes to locate mdat cleanly
    pos = 0
    mdat_start = -1
    mdat_end = len(data)
    while pos + 8 <= len(data):
        sz = struct.unpack(">I", data[pos : pos + 4])[0]
        box_type = data[pos + 4 : pos + 8]
        header = 8
        if sz == 1 and pos + 16 <= len(data):
            sz = struct.unpack(">Q", data[pos + 8 : pos + 16])[0]
            header = 16
        elif sz == 0:
            sz = len(data) - pos
        if box_type == b"mdat":
            mdat_start = pos + header
            mdat_end = min(len(data), pos + sz)
            break
        if sz < 8:
            break
        pos += sz

    if mdat_start < 0:
        return []

    records: List[TelemetryFrame] = []
    p = mdat_start
    frame_idx = 0
    while p + 4 < mdat_end:
        nal_sz = struct.unpack(">I", data[p : p + 4])[0]
        if nal_sz <= 0 or p + 4 + nal_sz > mdat_end:
            break
        nal_type = data[p + 4] & 0x1F
        if nal_type == 6:  # SEI
            raw = _strip_epb(data[p + 4 : p + 4 + nal_sz])
            m = raw.find(b"\x42\x42\x69")
            if m >= 0:
                pb = raw[m + 3 :]
                if pb.endswith(b"\x80"):
                    pb = pb[:-1]
                tf = TelemetryFrame(frame_idx=frame_idx, time_sec=frame_idx / fps)
                i = 0
                n = len(pb)
                while i < n:
                    tag, i = _read_varint(pb, i)
                    fn, wt = tag >> 3, tag & 7
                    if wt == 0:
                        v, i = _read_varint(pb, i)
                        if fn == 2:
                            tf.gear = v
                        elif fn == 3:
                            tf.frame_seq_no = v
                        elif fn == 7:
                            tf.blinker_left = bool(v)
                        elif fn == 8:
                            tf.blinker_right = bool(v)
                        elif fn == 9:
                            tf.brake_applied = bool(v)
                        elif fn == 10:
                            tf.autopilot_state = v
                    elif wt == 1:
                        if i + 8 > n:
                            break
                        v = struct.unpack("<d", pb[i : i + 8])[0]
                        i += 8
                        if fn == 14:
                            tf.accel_x = v
                        elif fn == 15:
                            tf.accel_y = v
                        elif fn == 16:
                            tf.accel_z = v
                    elif wt == 5:
                        if i + 4 > n:
                            break
                        v = struct.unpack("<f", pb[i : i + 4])[0]
                        i += 4
                        if fn == 4:
                            tf.speed_mps = v
                        elif fn == 5:
                            tf.accel_pedal = v
                        elif fn == 6:
                            tf.steering_deg = v
                    elif wt == 2:
                        ln, i = _read_varint(pb, i)
                        i += ln
                    else:
                        break
                records.append(tf)
                frame_idx += 1
        p += 4 + nal_sz

    return records


def resolve_clip_paths(clip_prefix_or_dir: str) -> Tuple[Dict[str, str], dict]:
    """
    Accept either:
      - Full base prefix: F:\\TeslaCam\\SavedClips\\2026-10-02_12-43-14\\2026-10-02_12-42-00
      - A specific mp4 file: ...-front.mp4
      - A SavedClips/SentryClips folder (picks the main full 60s clip right before the event)
    Returns (cam_paths_dict, event_meta_dict).
    """
    p = os.path.abspath(clip_prefix_or_dir)
    event_meta = {}

    if os.path.isdir(p):
        ev_file = os.path.join(p, "event.json")
        if os.path.exists(ev_file):
            try:
                with open(ev_file, "r", encoding="utf-8") as f:
                    event_meta = json.load(f)
            except Exception:
                pass
        fronts = sorted(glob.glob(os.path.join(p, "*-front.mp4")))
        if not fronts:
            raise FileNotFoundError(f"No *-front.mp4 clips found in {p}")
        chosen = fronts[-2] if len(fronts) >= 2 else fronts[-1]
        base = chosen[: -len("-front.mp4")]
    else:
        for suffix in ("-front.mp4", "-back.mp4", "-left_repeater.mp4", "-right_repeater.mp4"):
            if p.endswith(suffix):
                p = p[: -len(suffix)]
                break
        base = p
        ev_file = os.path.join(os.path.dirname(base), "event.json")
        if os.path.exists(ev_file):
            try:
                with open(ev_file, "r", encoding="utf-8") as f:
                    event_meta = json.load(f)
            except Exception:
                pass

    cams = {}
    for cam in ("front", "back", "left_repeater", "right_repeater"):
        fp = f"{base}-{cam}.mp4"
        if not os.path.exists(fp):
            raise FileNotFoundError(f"Missing camera file: {fp}")
        cams[cam] = fp

    event_meta.setdefault("clip_name", os.path.basename(base))
    return cams, event_meta


class SynchronizedTeslaClip:
    """
    Reads synchronized 4-camera frames (front, back, left_repeater, right_repeater)
    along with per-frame SEI telemetry.
    """

    def __init__(self, clip_prefix_or_dir: str):
        self.cam_paths, self.event_meta = resolve_clip_paths(clip_prefix_or_dir)
        self.caps: Dict[str, cv2.VideoCapture] = {}
        self.frame_counts: Dict[str, int] = {}
        self.fps = 36.0

        for cam, path in self.cam_paths.items():
            cap = cv2.VideoCapture(path)
            if not cap.isOpened():
                raise RuntimeError(f"Failed to open {path}")
            self.caps[cam] = cap
            self.frame_counts[cam] = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if cam == "front":
                f = cap.get(cv2.CAP_PROP_FPS)
                if f > 1.0:
                    self.fps = float(f)

        self.telemetry = parse_mp4_sei(self.cam_paths["front"], fps=self.fps)
        self.total_frames = self.frame_counts["front"]
        self.duration_sec = self.total_frames / self.fps
        self._cur_pos = {cam: 0 for cam in self.caps}
        self._last_frames: Dict[str, Optional[np.ndarray]] = {cam: None for cam in self.caps}

    def seek_frame(self, front_idx: int):
        front_idx = max(0, min(front_idx, self.total_frames - 1))
        ratio = front_idx / max(1, self.total_frames - 1)
        for cam, cap in self.caps.items():
            target = int(round(ratio * max(0, self.frame_counts[cam] - 1)))
            cap.set(cv2.CAP_PROP_POS_FRAMES, target)
            self._cur_pos[cam] = target
            self._last_frames[cam] = None

    def read_at(self, front_idx: int) -> Tuple[Optional[Dict[str, np.ndarray]], TelemetryFrame]:
        """
        Read synchronized BGR frames for front_idx. Uses sequential advance whenever
        possible to avoid slow H.264 keyframe seeking.
        """
        if front_idx >= self.total_frames:
            return None, TelemetryFrame(front_idx, front_idx / self.fps)

        ratio = front_idx / max(1, self.total_frames - 1)
        frames: Dict[str, np.ndarray] = {}

        for cam, cap in self.caps.items():
            target = int(round(ratio * max(0, self.frame_counts[cam] - 1)))
            cur = self._cur_pos[cam]

            if target == cur - 1 and self._last_frames[cam] is not None:
                # Duplicate previous frame (when back has slightly fewer frames than front)
                frames[cam] = self._last_frames[cam]
                continue
            elif target < cur - 1 or target > cur + 10:
                cap.set(cv2.CAP_PROP_POS_FRAMES, target)
                cur = target

            frame = self._last_frames[cam]
            while cur <= target:
                ok, f = cap.read()
                if not ok:
                    break
                frame = f
                cur += 1
            self._cur_pos[cam] = cur
            self._last_frames[cam] = frame
            if frame is None:
                return None, TelemetryFrame(front_idx, front_idx / self.fps)
            frames[cam] = frame

        if self.telemetry:
            t_idx = min(front_idx, len(self.telemetry) - 1)
            tel = self.telemetry[t_idx]
        else:
            tel = TelemetryFrame(front_idx, front_idx / self.fps)

        return frames, tel

    def close(self):
        for cap in self.caps.values():
            cap.release()


if __name__ == "__main__":
    clip = SynchronizedTeslaClip(r"F:\TeslaCam\SavedClips\2026-10-02_12-43-14\2026-10-02_12-42-00")
    print(f"Loaded {clip.event_meta['clip_name']}: {clip.total_frames} frames @ {clip.fps:.2f} fps ({clip.duration_sec:.1f}s)")
    print(f"SEI telemetry records: {len(clip.telemetry)}")
    clip.seek_frame(540)
    frs, tel = clip.read_at(540)
    print(f"Frame 540: speed={tel.speed_kmh:.1f}km/h steer={tel.steering_deg:.1f}deg bR={tel.blinker_right} shapes={[(k, v.shape) for k, v in frs.items()]}")
    clip.close()
