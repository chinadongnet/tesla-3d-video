"""
Grand Side-by-Side Benchmark: NeuralSRender 5B vs NVIDIA Cosmos-Transfer2.5-2B
on identical 81-frame Beijing Jiaoda East Rd 3D chase G-Buffers
(`scripts/compare_world_models_81f.py`).
"""

import argparse
import json
import os
import subprocess
import sys

import cv2
import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT_DIR, "scripts"))
from eval_neuralsrender_ab import eval_variant, load_frames


def write_rgb_mp4(frames, out_path: str, fps: float = 16.0, crf: int = 16):
    H, W = frames[0].shape[:2]
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{W}x{H}", "-pix_fmt", "rgb24",
        "-r", f"{fps:.3f}", "-i", "-",
        "-c:v", "libx264", "-preset", "fast", "-crf", str(crf),
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        out_path,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
    for fr in frames:
        proc.stdin.write(np.ascontiguousarray(fr).tobytes())
    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed ({rc}) writing {out_path}")


def label_box(rgb: np.ndarray, title: str, accent=(90, 220, 255)) -> np.ndarray:
    out = rgb.copy()
    cv2.rectangle(out, (0, 0), (min(out.shape[1], len(title) * 9 + 24), 28), (14, 18, 26), -1)
    cv2.putText(out, title, (10, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.50, accent, 1, cv2.LINE_AA)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gbuf-dir", default=os.path.join(ROOT_DIR, "output", "neuralsrender_poc", "832x480_81f_camera"))
    ap.add_argument("--cosmos-mp4", required=True)
    ap.add_argument("--cosmos-meta", default="")
    ap.add_argument("--out-dir", default=os.path.join(ROOT_DIR, "output", "cosmos_transfer25_poc", "832x480_81f"))
    ap.add_argument("--num-frames", type=int, default=81)
    ap.add_argument("--fps", type=float, default=16.0)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    nsr_3ch_mp4 = os.path.join(args.gbuf_dir, "nsrender_jiaoda_81f_3ch_out.mp4")
    nsr_5ch_mp4 = os.path.join(args.gbuf_dir, "nsrender_jiaoda_81f_official_out.mp4")

    print("=== QUANTITATIVE WORLD MODEL BENCHMARK (81 frames @ 832x480) ===")
    eval_variant("1. NeuralSRender 5B (3-Ch Tuned ZeroMat)", args.gbuf_dir, nsr_3ch_mp4, n=args.num_frames)
    eval_variant("2. NeuralSRender 5B (5-Ch Official)", args.gbuf_dir, nsr_5ch_mp4, n=args.num_frames)
    eval_variant("3. NVIDIA Cosmos-Transfer2.5-2B", args.gbuf_dir, args.cosmos_mp4, n=args.num_frames)

    if args.cosmos_meta and os.path.exists(args.cosmos_meta):
        meta = json.load(open(args.cosmos_meta, "r", encoding="utf-8"))
        print(
            f"\n[Cosmos Runtime] denoise={meta['denoise_sec']}s | total={meta['total_sec']}s | "
            f"peak_vram={meta['peak_vram_gb']} GB | scales=(d={meta['depth_scale']}, e={meta['edge_scale']}, b={meta['blur_scale']})"
        )

    gt = load_frames(os.path.join(args.gbuf_dir, "real_4cam_gt.mp4"), args.num_frames)
    bc = load_frames(os.path.join(args.gbuf_dir, "basecolor.mp4"), args.num_frames)
    ns3 = load_frames(nsr_3ch_mp4, args.num_frames)
    cos = load_frames(args.cosmos_mp4, args.num_frames)

    # 2x2 video (1664x960)
    grid_frames = []
    for i in range(args.num_frames):
        top = np.hstack([
            label_box(gt[i], f"Real 4-Cam F:\\TeslaCam GT (f={i})", (255, 220, 120)),
            label_box(bc[i], f"3D Scene G-Buffer BaseColor (f={i})", (180, 210, 255)),
        ])
        bot = np.hstack([
            label_box(ns3[i], f"NeuralSRender 5B (3-Ch Tuned) (f={i})", (100, 235, 255)),
            label_box(cos[i], f"NVIDIA Cosmos-Transfer2.5-2B (f={i})", (120, 255, 160)),
        ])
        grid_frames.append(np.vstack([top, bot]))

    compare_mp4 = os.path.join(args.out_dir, "world_model_ab_81f_compare.mp4")
    write_rgb_mp4(grid_frames, compare_mp4, fps=args.fps, crf=16)

    # 4-timestamp x 4-column high-res sheet (also includes 5-Ch Official? Keep 4 clean columns!)
    sample_idxs = [0, args.num_frames // 3, (2 * args.num_frames) // 3, args.num_frames - 1]
    rows = []
    for si in sample_idxs:
        row = np.hstack([
            label_box(gt[si], f"Real 4-Cam GT (f={si})", (255, 220, 120)),
            label_box(bc[si], f"3D BaseColor (f={si})", (180, 210, 255)),
            label_box(ns3[si], f"NeuralSRender 5B 3-Ch (f={si})", (100, 235, 255)),
            label_box(cos[si], f"Cosmos-Transfer2.5-2B (f={si})", (120, 255, 160)),
        ])
        rows.append(row)
    sheet_jpg = os.path.join(args.out_dir, "world_model_ab_81f_sheet.jpg")
    cv2.imwrite(sheet_jpg, cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 94])

    print(f"\n[COMPARE_OK] mp4={compare_mp4} ({os.path.getsize(compare_mp4)/1e6:.2f} MB)")
    print(f"[COMPARE_OK] sheet={sheet_jpg} ({os.path.getsize(sheet_jpg)/1e6:.2f} MB)")


if __name__ == "__main__":
    main()
