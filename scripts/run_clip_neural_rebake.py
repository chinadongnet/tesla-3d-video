"""
Fast Single-Session NeuralSRender 5B Texture Re-Bake Orchestrator (`scripts/run_clip_neural_rebake.py`).

Optimizations (~5x faster than v1):
  1. Single persistent GL session (`export_neuralsrender_gbuffers.py --batch-starts ... --skip-opengl-raw`).
  2. Single persistent GPU-resident DiffSynth session (`run_neuralsrender_infer.py --gbuf-dirs ... --skip-compare`,
     zero CPU/PCIe offloading on 32 GB VRAM!).
  3. Compact static-bake temporal profile: `--quality fast` uses `49f @ 8fps, 16 steps` (3 passes = 147 frames
     covering ~16s); `--quality high` uses `81f @ 16fps, 24 steps`.
  4. PyTorch CUDA inverse-projective baker (`~10-15s`) producing tight HD corridor ortho (`nsr_ortho_bounds`).
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from typing import List, Tuple

import cv2
import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def emit_progress(pct: int, msg: str):
    print(f"PROGRESS|{max(0, min(100, int(pct)))}|{msg}", flush=True)


def analyze_lighting_and_prompt(cdir: str, scene: dict, hd_meta: dict) -> Tuple[str, str, float]:
    """Detect sunny_day / overcast_day / rainy_dusk / neon_night from raw front-cam frames."""
    city = str(scene.get("meta", {}).get("city") or "Beijing").strip()
    street = str(scene.get("meta", {}).get("street") or "city avenue").strip()
    mp4_path = os.path.join(cdir, "raw_4cam_sync.mp4")

    lums, b_minus_r, wet_scores, top_lums = [], [], [], []
    if os.path.exists(mp4_path):
        cap = cv2.VideoCapture(mp4_path)
        n_fr = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        for frac in (0.15, 0.40, 0.65, 0.85):
            cap.set(cv2.CAP_PROP_POS_FRAMES, min(n_fr - 1, int(n_fr * frac)))
            ok, bgr = cap.read()
            if not ok:
                continue
            fh, fw = bgr.shape[:2]
            front_top = bgr[: int(fh * 0.22), : fw // 2].astype(np.float32)
            front_all = bgr[: fh // 2, : fw // 2].astype(np.float32)
            road_bot = bgr[int(fh * 0.28) : fh // 2, : fw // 2].astype(np.float32)
            lums.append(float(front_all.mean()))
            top_lums.append(float(front_top.mean()))
            b_minus_r.append(float(front_top[:, :, 0].mean() - front_top[:, :, 2].mean()))
            # Wet asphalt shows high specular tail (p98 - median) & glossy low-saturation contrast on lower road
            rg = road_bot.mean(axis=2)
            wet_scores.append(float(np.percentile(rg, 98) - np.median(rg)))
        cap.release()

    lum = float(np.mean(lums)) if lums else float(np.mean(hd_meta.get("fog_col", [0.78, 0.80, 0.83])) * 255.0)
    top_lum = float(np.mean(top_lums)) if top_lums else lum
    br = float(np.mean(b_minus_r)) if b_minus_r else 0.0
    wet = float(np.mean(wet_scores)) if wet_scores else 0.0

    # Low top-sky luminance (<68) is a strong night indicator even when streetlights brighten road mean
    is_night = (lum < 64.0) or (top_lum < 56.0)
    # Rainy/wet dusk: overcast/muted sky (lum 64..122, low blue excess) + bright specular road reflections
    is_rainy = (not is_night) and (64.0 <= lum <= 122.0) and (wet >= 78.0) and (br <= 14.0)

    common_tail = (
        "Clean photorealistic empty multi-lane asphalt road with crisp existing white lane markings, "
        "no extra painted arrows or cluttered yellow markings, clean curbs and sidewalks, authentic urban "
        "roadside architecture with sharp real glass, brick and concrete textures, natural real-world camera "
        "exposure. A glossy deep blue Tesla Model Y drives smoothly forward along the center lane."
    )
    if is_night:
        lighting = "neon_night"
        prompt = (
            f"Realistic high-definition elevated follow-camera night driving view along an illuminated urban avenue "
            f"({city} {street}) under a dark clear night sky, glowing warm streetlights, lit office and residential "
            f"building windows, subtle storefront signs, and natural specular reflections on dark asphalt. "
            + common_tail
        )
    elif is_rainy:
        lighting = "rainy_dusk"
        prompt = (
            f"Realistic high-definition elevated follow-camera driving view along a wet urban street ({city} {street}) "
            f"at rainy dusk under a misty cool overcast sky, realistic wet reflective asphalt pavement mirroring "
            f"streetlights, building windows and traffic signals, crisp brick and office buildings along both sides. "
            + common_tail
        )
    elif lum >= 96.0 and br > 14.0:
        lighting = "sunny_day"
        prompt = (
            f"Realistic high-definition elevated follow-camera driving view along a wide urban avenue ({city} {street}) "
            f"on a clear sunny winter afternoon under a crisp blue sky, bright natural sunlight and realistic soft ground shadows. "
            + common_tail
        )
    else:
        lighting = "overcast_day"
        prompt = (
            f"Realistic high-definition elevated follow-camera driving view along an urban street ({city} {street}) "
            f"under soft natural overcast daylight with clean even illumination and subtle diffused shadows. "
            + common_tail
        )
    return lighting, prompt, lum


def compute_pass_starts(duration_sec: float, pass_dur: float, step_sec: float, max_passes: int) -> List[float]:
    max_start = max(0.0, duration_sec - pass_dur - 0.1)
    if max_start <= 0.15:
        return [0.0]
    starts = []
    t = 0.0
    while t < max_start and len(starts) < max_passes:
        starts.append(round(t, 2))
        t += step_sec
    if (not starts or max_start - starts[-1] >= 1.2) and len(starts) < max_passes:
        starts.append(round(max_start, 2))
    elif starts and max_start - starts[-1] >= 1.2 and len(starts) >= max_passes:
        starts[-1] = round(max_start, 2)
    return starts


def run_step_stream(cmd: List[str], label: str, on_line=None):
    print(f"[Orchestrator] Running {label}: {' '.join(cmd)}", flush=True)
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    proc = subprocess.Popen(
        cmd,
        cwd=ROOT_DIR,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
        env=env,
    )
    assert proc.stdout is not None
    for raw_ln in proc.stdout:
        ln = raw_ln.rstrip("\r\n")
        if ln:
            print(ln, flush=True)
            if on_line is not None:
                on_line(ln)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"{label} failed with exit code {rc}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip-dir", required=True, help="Path to cached output/clip_cache/3dai_* directory")
    ap.add_argument("--quality", choices=["fast", "high"], default="fast", help="fast: 49f@8fps 16 steps (~2.5m); high: 81f@16fps 24 steps (~5m)")
    ap.add_argument("--steps", type=int, default=0, help="Override diffusion steps (0 = quality preset default)")
    ap.add_argument("--max-passes", type=int, default=4, help="Maximum overlapping passes")
    ap.add_argument("--keep-passes", action="store_true", help="Keep temporary _nsr_passes/ directory after baking")
    ap.add_argument("--reuse-passes", action="store_true", help="Reuse already generated *_out.mp4 passes if present")
    args = ap.parse_args()

    t_all = time.time()
    cdir = os.path.abspath(args.clip_dir)
    for req in ("scene.json", "hd_meta.json", "actors_4dgs.npz"):
        rp = os.path.join(cdir, req)
        if not os.path.exists(rp):
            raise FileNotFoundError(f"Missing required clip asset: {rp}")

    scene = json.load(open(os.path.join(cdir, "scene.json"), "r", encoding="utf-8"))
    hd_meta = json.load(open(os.path.join(cdir, "hd_meta.json"), "r", encoding="utf-8"))
    fps_src = float(scene["meta"]["fps"])
    dur_s = float(scene["meta"].get("duration_sec", len(scene["ego_frames"]) / max(1.0, fps_src)))

    if args.quality == "fast":
        num_frames, out_fps, step_sec, default_steps = 49, 8.0, 5.4, 16
    else:
        num_frames, out_fps, step_sec, default_steps = 81, 16.0, 4.8, 24
    steps = args.steps if args.steps > 0 else default_steps
    pass_dur = (num_frames - 1) / out_fps

    lighting, prompt, lum = analyze_lighting_and_prompt(cdir, scene, hd_meta)
    starts = compute_pass_starts(dur_s, pass_dur=pass_dur, step_sec=step_sec, max_passes=max(1, args.max_passes))
    tags = [f"pass_{i}" for i in range(len(starts))]
    py = sys.executable

    emit_progress(5, f"光照检测: {lighting} (lum={lum:.1f})，{args.quality} 模式 ({num_frames}f@{out_fps:.0f}fps, {steps}步) 规划 {len(starts)} 段...")
    print(f"[Orchestrator] clip={os.path.basename(cdir)} | dur={dur_s:.1f}s | lighting={lighting} (lum={lum:.1f}) | quality={args.quality} | starts={starts}", flush=True)
    print(f"[Orchestrator] prompt={prompt}", flush=True)

    passes_root = os.path.join(cdir, "_nsr_passes")
    os.makedirs(passes_root, exist_ok=True)
    pass_dirs = [os.path.join(passes_root, t) for t in tags]

    export_script = os.path.join(ROOT_DIR, "scripts", "export_neuralsrender_gbuffers.py")
    infer_script = os.path.join(ROOT_DIR, "scripts", "run_neuralsrender_infer.py")
    bake_script = os.path.join(ROOT_DIR, "scripts", "bake_neuralsrender_to_webgl.py")

    have_all_gbuf = args.reuse_passes and all(os.path.exists(os.path.join(d, "bake_meta.json")) and os.path.exists(os.path.join(d, "basecolor.mp4")) for d in pass_dirs)
    have_all_out = args.reuse_passes and all(os.path.isdir(d) and any(f.endswith("_out.mp4") for f in os.listdir(d)) for d in pass_dirs)

    t_exp = time.time()
    if not have_all_gbuf:
        emit_progress(10, f"单会话批量导出 {len(starts)} 段静态 G-Buffer ({num_frames}f@{out_fps:.0f}fps)...")
        run_step_stream(
            [
                py,
                export_script,
                "--clip-dir", cdir,
                "--out-dir", passes_root,
                "--batch-starts", ",".join(f"{s:.2f}" for s in starts),
                "--batch-tags", ",".join(tags),
                "--width", "832",
                "--height", "480",
                "--num-frames", str(num_frames),
                "--fps", str(out_fps),
                "--normal-mode", "camera",
                "--mat-mode", "vehicles_only",
                "--clean-static-bake",
                "--hide-trees",
                "--fov-override", "54.0",
                "--skip-opengl-raw",
            ],
            "BatchGBufferExport",
        )
    exp_s = time.time() - t_exp

    t_inf = time.time()
    if not have_all_out:
        emit_progress(22, f"GPU 常驻单会话加载 NeuralSRender 5B，开始 {len(starts)} 段扩散重绘 ({steps}步)...")
        def _on_infer_line(ln: str):
            if ln.startswith("PROGRESS_PASS|"):
                parts = ln.split("|")
                if len(parts) >= 3 and "/" in parts[1]:
                    cur, tot = parts[1].split("/", 1)
                    pct = 22 + int(58 * int(cur) / max(1, int(tot)))
                    emit_progress(pct, f"NeuralSRender 5B 完成第 {cur}/{tot} 段 ({parts[2]}s)...")

        run_step_stream(
            [
                py,
                infer_script,
                "--gbuf-dirs", *pass_dirs,
                "--tags", *[f"nsr_{t}" for t in tags],
                "--width", "832",
                "--height", "480",
                "--num-frames", str(num_frames),
                "--fps", str(out_fps),
                "--steps", str(steps),
                "--cfg-scale", "5.0",
                "--seed", "42",
                "--skip-compare",
                "--prompt", prompt,
            ],
            "BatchNeuralSRenderInfer",
            on_line=_on_infer_line,
        )
    inf_s = time.time() - t_inf

    t_bak = time.time()
    emit_progress(82, f"CUDA 加速逆投影 Huber 融合烘焙 {len(pass_dirs) * num_frames} 帧至高清紧凑走廊贴图...")
    run_step_stream(
        [py, bake_script, "--clip-dir", cdir, "--pass-dirs", *pass_dirs],
        "CUDABake",
    )
    bak_s = time.time() - t_bak

    for fn in ("ortho_nsr.png", "facade_left_nsr.png", "facade_right_nsr.png", "sky_pano_nsr.png", "nsr_rebake_meta.json"):
        fp = os.path.join(cdir, fn)
        if not os.path.isfile(fp) or os.path.getsize(fp) < 256:
            raise RuntimeError(f"Expected output missing or empty: {fp}")

    if not args.keep_passes and os.path.isdir(passes_root):
        emit_progress(96, "正在清理临时 _nsr_passes 中间视频缓存...")
        shutil.rmtree(passes_root, ignore_errors=True)

    meta_out = json.load(open(os.path.join(cdir, "nsr_rebake_meta.json"), "r", encoding="utf-8"))
    meta_out["timing_sec"] = {
        "export": round(exp_s, 1),
        "infer": round(inf_s, 1),
        "bake": round(bak_s, 1),
        "total": round(time.time() - t_all, 1),
    }
    meta_out["quality"] = args.quality
    meta_out["lighting"] = lighting
    with open(os.path.join(cdir, "nsr_rebake_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta_out, f, indent=2, ensure_ascii=False)

    emit_progress(
        100,
        f"神经烘焙完成 ({meta_out['timing_sec']['total']}s)! "
        f"路面 {meta_out['coverage_pct']['ortho']}% / 左 {meta_out['coverage_pct']['facade_left']}% / 右 {meta_out['coverage_pct']['facade_right']}%",
    )
    print(
        f"[CLIP_NSR_REBAKE_DONE] {cdir} | lighting={lighting} | timing={meta_out['timing_sec']} | "
        f"cov={meta_out['coverage_pct']} | has_bldg={meta_out.get('has_buildings')}",
        flush=True,
    )


if __name__ == "__main__":
    main()
