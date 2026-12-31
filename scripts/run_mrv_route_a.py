"""
Route A Runner (`scripts/run_mrv_route_a.py`):
  - `--ab-test`: Fast 3-arm zero-shot visual comparison on `jiaoda` (`33` frames @ `832x480`, 16 fps):
      * Arm A1: `reactive_scene_lock_ego` + `CausVid` (6 steps, cfg=1.0, cond=1.0)
      * Arm A2: `reactive_scene_lock_ego` + Base `Wan2.1-VACE` (18 steps, cfg=3.5, cond=1.0)
      * Arm A3: `inpaint_holes_lock_ego` + `CausVid` (6 steps, cfg=1.0, cond=1.0)
    Writes `output/mrv_route_a/ab_audit_jiaoda.jpg` + `ab_metrics.json`.
  - `--full --arm <a1|a2|a3>`: Full 81-frame (5.06s @ 16 fps) showcase synthesis on `jiaoda` and `laiguangying`.
    Writes per-clip MP4s (`output`, `control`, `front`, `3panel`), 4-timestamp audit sheet, and `mrv_metrics.json`.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from typing import List

import cv2
import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT_DIR, "src"))

from mini_reality_view_engine import CleanedChaseSplatBuilder, TrainedCausVidSynthesizer, WanVACECausVidSynthesizer

OUT_DIR = os.path.join(ROOT_DIR, "output", "mrv_route_a")
CALIB_PATH = os.path.join(ROOT_DIR, "config", "calibration.json")

CLIP_DEFS = {
    "jiaoda": (r"F:\TeslaCam\SavedClips\2026-12-13_16-08-15\2026-12-13_16-06-46", 6.0),
    "laiguangying": (r"F:\TeslaCam\SavedClips\2026-11-21_12-31-51\2026-11-21_12-30-48", 6.0),
}

ARM_CONFIGS = {
    "b1": {
        "label": "B1: Inpaint + Base VACE (18s + Ref)",
        "mask_mode": "inpaint_holes_lock_ego",
        "use_causvid": False,
        "steps": 18,
        "guidance": 3.5,
        "conditioning_scale": 1.0,
        "use_ref_image": True,
        "causvid_scale": 0.70,
    },
    "b2": {
        "label": "B2: Inpaint + CausVid (8s + Ref)",
        "mask_mode": "inpaint_holes_lock_ego",
        "use_causvid": True,
        "steps": 8,
        "guidance": 1.0,
        "conditioning_scale": 1.0,
        "use_ref_image": True,
        "causvid_scale": 0.70,
    },
    "b4": {
        "label": "B4: Inpaint + CausVid (8s, NoRef)",
        "mask_mode": "inpaint_holes_lock_ego",
        "use_causvid": True,
        "steps": 8,
        "guidance": 1.0,
        "conditioning_scale": 1.0,
        "use_ref_image": False,
        "causvid_scale": 0.70,
    },
    "trained_causvid": {
        "label": "Trained vace_blocks LoRA + CausVid U6",
        "trained": True,
        "use_causvid": True,
        "steps": 6,
        "flow_shift": 5.0,
        "guidance": 1.0,
        "conditioning_scale": 1.3,
        "causvid_scale": 0.70,
        "window_stride": 8,
        "ego_blend": 0.55,
    },
    "trained_unipc20": {
        "label": "Trained vace_blocks LoRA + UniPC 20s",
        "trained": True,
        "use_causvid": False,
        "steps": 20,
        "flow_shift": 3.0,
        "guidance": 1.0,
        "conditioning_scale": 1.15,
        "causvid_scale": 0.0,
        "window_stride": 8,
        "ego_blend": 0.55,
    },
}


def _encode_rgb_mp4(frames_u8: np.ndarray, out_mp4: str, fps: float = 16.0):
    N, H, W = frames_u8.shape[:3]
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{W}x{H}", "-pix_fmt", "rgb24",
        "-r", f"{fps:.3f}", "-i", "-",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
        "-g", "16", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        out_mp4,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for i in range(N):
        proc.stdin.write(np.ascontiguousarray(frames_u8[i]).tobytes())
    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed ({rc}) writing {out_mp4}")


def _label_tile(rgb_u8: np.ndarray, title: str, bg=(14, 19, 30)) -> np.ndarray:
    h, w = rgb_u8.shape[:2]
    pad = 30
    out = np.full((h + pad, w, 3), bg, dtype=np.uint8)
    out[pad:, :, :] = rgb_u8
    cv2.putText(out, title, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (240, 246, 255), 1, cv2.LINE_AA)
    return out


def _save_control_cache(pack: dict, cache_npz: str):
    meta = {k: v for k, v in pack.items() if not isinstance(v, np.ndarray)}
    os.makedirs(os.path.dirname(cache_npz), exist_ok=True)
    np.savez_compressed(
        cache_npz,
        meta_json=np.array(json.dumps(meta, ensure_ascii=False)),
        front_u8=pack["front_u8"],
        splat_u8=pack["splat_u8"],
        control_u8=pack["control_u8"],
        ego_rgb_u8=pack["ego_rgb_u8"],
        ego_alpha_u8=pack["ego_alpha_u8"],
        splat_alpha_u8=pack["splat_alpha_u8"],
        front_ref_u8=pack["front_ref_u8"],
    )


def _load_control_cache(cache_npz: str) -> dict:
    d = np.load(cache_npz, allow_pickle=False)
    pack = json.loads(str(d["meta_json"]))
    for k in ("front_u8", "splat_u8", "control_u8", "ego_rgb_u8", "ego_alpha_u8", "splat_alpha_u8"):
        pack[k] = d[k]
    pack["front_ref_u8"] = d["front_ref_u8"] if "front_ref_u8" in d else pack["front_u8"][len(pack["front_u8"]) // 2]
    return pack


def _ensure_control_pack(clip_name: str, num_frames: int, fps: float, rebuild: bool = False) -> dict:
    cache_npz = os.path.join(OUT_DIR, f"{clip_name}_control_{num_frames}f.npz")
    if os.path.exists(cache_npz) and not rebuild:
        print(f"[Cache] Loading cached control pack: {cache_npz}", flush=True)
        return _load_control_cache(cache_npz)
    pref, s0 = CLIP_DEFS[clip_name]
    builder = CleanedChaseSplatBuilder(ROOT_DIR, device="cuda", width=832, height=480)
    try:
        pack = builder.build_control_sequence(
            clip_prefix=pref,
            calib_path=CALIB_PATH,
            start_sec=s0,
            num_frames=num_frames,
            render_fps=fps,
            num_front_kf=24,
            num_rep_kf=10,
        )
    finally:
        builder.release()
    _save_control_cache(pack, cache_npz)
    return pack


def _build_contact_sheet(columns: List[tuple], frame_idxs: List[int], out_jpg: str, tile_w: int = 416, tile_h: int = 240):
    rows = []
    for fi in frame_idxs:
        tiles = []
        for lbl, arr in columns:
            im = cv2.resize(arr[fi], (tile_w, tile_h), interpolation=cv2.INTER_AREA)
            tiles.append(_label_tile(im, f"{lbl}  [f{fi:02d}]"))
        rows.append(np.concatenate(tiles, axis=1))
    sheet = np.concatenate(rows, axis=0)
    cv2.imwrite(out_jpg, cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"[Audit] Saved contact sheet: {out_jpg} ({sheet.shape[1]}x{sheet.shape[0]})", flush=True)


def run_ab_test(clip_name: str, num_frames: int, fps: float, rebuild_ctrl: bool, cond_scale: float):
    os.makedirs(OUT_DIR, exist_ok=True)
    pack = _ensure_control_pack(clip_name, num_frames, fps, rebuild=rebuild_ctrl)

    results = {}
    metrics = {
        "clip": clip_name,
        "num_frames": num_frames,
        "fps": fps,
        "build_sec": pack["build_sec"],
        "static_count": pack["static_count"],
        "obs_alpha_mean": pack["obs_alpha_mean"],
        "road_bot_a": pack.get("road_bot_a", 0.0),
        "arms": {},
    }

    # Base VACE Round-3 arm (B1 Inpaint + Ref)
    cfg_b1 = ARM_CONFIGS["b1"]
    synth_base = WanVACECausVidSynthesizer(ROOT_DIR, use_causvid=False)
    try:
        res_b1 = synth_base.synthesize(
            pack,
            mask_mode=cfg_b1["mask_mode"],
            steps=cfg_b1["steps"],
            guidance=cfg_b1["guidance"],
            conditioning_scale=cond_scale,
            use_ref_image=cfg_b1["use_ref_image"],
            recomposite_ego=True,
            seed=42,
        )
        results["b1"] = res_b1["frames_u8"]
        metrics["arms"]["b1"] = {k: v for k, v in res_b1.items() if not isinstance(v, np.ndarray)}
        _encode_rgb_mp4(res_b1["frames_u8"], os.path.join(OUT_DIR, f"ab_v3_{clip_name}_b1.mp4"), fps=fps)
    finally:
        synth_base.release()

    # CausVid Round-3 arms (B2 Ref=True, B4 Ref=False) on one model load
    synth_cv = WanVACECausVidSynthesizer(ROOT_DIR, use_causvid=True, causvid_scale=0.70)
    try:
        for arm_id in ("b2", "b4"):
            cfg = ARM_CONFIGS[arm_id]
            res = synth_cv.synthesize(
                pack,
                mask_mode=cfg["mask_mode"],
                steps=cfg["steps"],
                guidance=cfg["guidance"],
                conditioning_scale=cond_scale,
                use_ref_image=cfg["use_ref_image"],
                recomposite_ego=True,
                seed=42,
            )
            results[arm_id] = res["frames_u8"]
            metrics["arms"][arm_id] = {k: v for k, v in res.items() if not isinstance(v, np.ndarray)}
            metrics["arms"][arm_id]["causvid_stats"] = synth_cv.causvid_stats
            _encode_rgb_mp4(res["frames_u8"], os.path.join(OUT_DIR, f"ab_v3_{clip_name}_{arm_id}.mp4"), fps=fps)
    finally:
        synth_cv.release()

    sample_idxs = np.linspace(0, num_frames - 1, 4).round().astype(int).tolist()
    sheet_path = os.path.join(OUT_DIR, f"ab_audit_v3_{clip_name}.jpg")
    _build_contact_sheet(
        [
            ("Real Front Cam", pack["front_u8"]),
            ("3-Layer Control + Model Y", pack["control_u8"]),
            ("B1 Base 18s+Ref", results["b1"]),
            ("B2 CausVid 8s+Ref", results["b2"]),
            ("B4 CausVid 8s NoRef", results["b4"]),
        ],
        sample_idxs,
        sheet_path,
        tile_w=384,
        tile_h=222,
    )
    metrics_p = os.path.join(OUT_DIR, f"ab_metrics_v3_{clip_name}.json")
    json.dump(metrics, open(metrics_p, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps(metrics, ensure_ascii=False, indent=2), flush=True)


def run_full(clips: List[str], arm_id: str, num_frames: int, fps: float, rebuild_ctrl: bool, cond_scale: float, steps_override: int):
    os.makedirs(OUT_DIR, exist_ok=True)
    cfg = dict(ARM_CONFIGS[arm_id])
    if steps_override > 0:
        cfg["steps"] = steps_override

    packs = {c: _ensure_control_pack(c, num_frames, fps, rebuild=rebuild_ctrl) for c in clips}
    is_trained = bool(cfg.get("trained", False))
    if is_trained:
        synth = TrainedCausVidSynthesizer(
            ROOT_DIR,
            use_causvid=cfg["use_causvid"],
            causvid_scale=cfg.get("causvid_scale", 0.70),
            vace_scale=cfg.get("conditioning_scale", 1.3),
        )
    else:
        synth = WanVACECausVidSynthesizer(ROOT_DIR, use_causvid=cfg["use_causvid"], causvid_scale=cfg.get("causvid_scale", 0.70))
    metrics_p = os.path.join(OUT_DIR, "mrv_metrics.json")
    metrics = json.load(open(metrics_p, "r", encoding="utf-8")) if os.path.exists(metrics_p) else {}
    try:
        for cname in clips:
            pack = packs[cname]
            if is_trained:
                res = synth.synthesize(
                    pack,
                    steps=cfg["steps"],
                    flow_shift=cfg.get("flow_shift", 5.0),
                    window_stride=cfg.get("window_stride", 8),
                    recomposite_ego=True,
                    ego_blend=cfg.get("ego_blend", 0.55),
                    seed=0,
                )
            else:
                res = synth.synthesize(
                    pack,
                    mask_mode=cfg["mask_mode"],
                    steps=cfg["steps"],
                    guidance=cfg["guidance"],
                    conditioning_scale=cond_scale,
                    use_ref_image=cfg.get("use_ref_image", True),
                    recomposite_ego=True,
                    seed=42,
                )
            out_u8 = res["frames_u8"]
            out_mp4 = os.path.join(OUT_DIR, f"{cname}_mrv_output.mp4")
            ctrl_mp4 = os.path.join(OUT_DIR, f"{cname}_mrv_control.mp4")
            front_mp4 = os.path.join(OUT_DIR, f"{cname}_mrv_front.mp4")
            panel_mp4 = os.path.join(OUT_DIR, f"{cname}_mrv_3panel.mp4")
            audit_jpg = os.path.join(OUT_DIR, f"{cname}_mrv_audit.jpg")

            _encode_rgb_mp4(out_u8, out_mp4, fps=fps)
            _encode_rgb_mp4(pack["control_u8"], ctrl_mp4, fps=fps)
            _encode_rgb_mp4(pack["front_u8"], front_mp4, fps=fps)

            # Build synchronized 3-panel MP4 (each 576x332 -> 1728x362)
            tw, th = 576, 332
            panel_frames = []
            for i in range(num_frames):
                p0 = _label_tile(cv2.resize(pack["front_u8"][i], (tw, th), interpolation=cv2.INTER_AREA), "Real Front Cam")
                p1 = _label_tile(cv2.resize(pack["control_u8"][i], (tw, th), interpolation=cv2.INTER_AREA), "Cleaned 3DGS + Blue Model Y")
                p2 = _label_tile(cv2.resize(out_u8[i], (tw, th), interpolation=cv2.INTER_AREA), f"Route A ({cfg['label']})")
                panel_frames.append(np.concatenate([p0, p1, p2], axis=1))
            _encode_rgb_mp4(np.stack(panel_frames, axis=0), panel_mp4, fps=fps)

            sample_idxs = np.linspace(0, num_frames - 1, 4).round().astype(int).tolist()
            _build_contact_sheet(
                [
                    ("Real Front Cam", pack["front_u8"]),
                    ("Cleaned 3DGS + Model Y", pack["control_u8"]),
                    (f"Route A Output ({arm_id.upper()})", out_u8),
                ],
                sample_idxs,
                audit_jpg,
                tile_w=480,
                tile_h=276,
            )

            metrics[cname] = {
                "city": pack.get("city", ""),
                "street": pack.get("street", ""),
                "arm": arm_id,
                "arm_label": cfg["label"],
                "num_frames": num_frames,
                "fps": fps,
                "duration_sec": round(num_frames / float(fps), 2),
                "resolution": "832x480",
                "static_splats": pack["static_count"],
                "obs_alpha_mean": pack["obs_alpha_mean"],
                "build_sec": pack["build_sec"],
                "gen_sec": res["gen_sec"],
                "sec_per_frame": res["sec_per_frame"],
                "gen_fps": res["gen_fps"],
                "peak_vram_gb": res["peak_vram_gb"],
                "steps": res["steps"],
                "guidance": res["guidance"],
                "conditioning_scale": res["conditioning_scale"],
                "mask_mode": res["mask_mode"],
                "output_mp4": os.path.basename(out_mp4),
                "control_mp4": os.path.basename(ctrl_mp4),
                "front_mp4": os.path.basename(front_mp4),
                "panel_mp4": os.path.basename(panel_mp4),
                "audit_jpg": os.path.basename(audit_jpg),
            }
    finally:
        synth.release()

    json.dump(metrics, open(metrics_p, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"\n=== FULL DONE! Metrics saved to {metrics_p} ===", flush=True)
    print(json.dumps(metrics, ensure_ascii=False, indent=2), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ab-test", action="store_true")
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--arm", choices=list(ARM_CONFIGS.keys()), default="b1")
    ap.add_argument("--clips", nargs="+", default=["jiaoda", "laiguangying"])
    ap.add_argument("--num-frames", type=int, default=0)
    ap.add_argument("--fps", type=float, default=16.0)
    ap.add_argument("--cond-scale", type=float, default=1.0)
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--rebuild-ctrl", action="store_true")
    args = ap.parse_args()

    if args.ab_test:
        nf = args.num_frames if args.num_frames > 0 else 33
        run_ab_test(args.clips[0], nf, args.fps, args.rebuild_ctrl, args.cond_scale)
    elif args.full:
        nf = args.num_frames if args.num_frames > 0 else 81
        run_full(args.clips, args.arm, nf, args.fps, args.rebuild_ctrl, args.cond_scale, args.steps)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
