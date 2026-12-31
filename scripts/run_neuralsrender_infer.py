"""
End-to-End Local Inference Runner for NeuralSRender (`Wan2.2-TI2V-5B` + `synthetic_city_lora` + `real_dv_lora`)
on RTX PRO 4500 Blackwell (32 GB VRAM) (`scripts/run_neuralsrender_infer.py`).

Key Engineering Optimizations:
  1. Zero Token / Zero Gate / 100% Offline Inference:
     - Precomputes positive & negative UMT5-XXL prompt embeddings using our local
       `models/Wan2.1-VACE-1.3B-diffusers/text_encoder` + `tokenizer` (`[1, 512, 4096]` BF16),
       then completely frees UMT5-XXL before loading `Wan2.2-TI2V-5B`!
  2. Native Blackwell 32GB VRAM Execution (~17–20 GB Peak VRAM, Zero PCIe Layer-Swap Thrashing):
     - Encodes the 5 G-Buffer videos (`basecolor`, `depth`, `normal`, `metallic`, `roughness`) via `Wan2.2_VAE`,
       offloads `Wan2.2_VAE` to CPU, and runs `Wan2.2-TI2V-5B` DiT (with fused `patch_embedding` 288-ch G-Buffer
       projector + Stage-I `synthetic_city_lora` + Stage-II `real_dv_lora`) 100% GPU-resident in BF16!
  3. Produces:
     - `neuralsrender_out.mp4` : Pure photorealistic NeuralSRender output video
     - `neuralsrender_4panel_compare.mp4` : Synchronized 2x2 comparison (`4-Cam Real F:\\TeslaCam GT` | `3D OpenGL Chase Scene` | `G-Buffers (BaseColor/Depth/Normal)` | `NeuralSRender Photorealistic Output`)
     - `neuralsrender_comparison_sheet.jpg` : Multi-timestamp high-res audit sheet for instant visual inspection.
"""

import argparse
import gc
import html
import os
import subprocess
import sys
import time
from typing import List

import cv2
import ftfy
import numpy as np
from PIL import Image
import regex as re
import torch
from transformers import AutoTokenizer, UMT5EncoderModel

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NSR_REPO_DIR = os.path.join(ROOT_DIR, "external_repos", "NeuralSRender")
sys.path.insert(0, NSR_REPO_DIR)

os.environ["TOKENIZERS_PARALLELISM"] = "false"


def clean_wan_prompt(text: str) -> str:
    text = ftfy.fix_text(text)
    text = html.unescape(html.unescape(text)).strip()
    text = re.sub(r"\s+", " ", text).strip()
    return text


@torch.no_grad()
def compute_umt5_prompt_embeds(
    pos_prompt: str,
    neg_prompt: str,
    umt5_dir: str,
    tok_dir: str,
    device: str = "cuda",
) -> tuple[torch.Tensor, torch.Tensor]:
    import hashlib
    cache_dir = os.path.join(ROOT_DIR, "models", "Wan2.2-TI2V-5B")
    os.makedirs(cache_dir, exist_ok=True)
    key = hashlib.sha256((pos_prompt + "|||" + neg_prompt).encode("utf-8")).hexdigest()[:16]
    cache_pt = os.path.join(cache_dir, f"_prompt_emb_{key}.pt")
    if os.path.exists(cache_pt):
        d = torch.load(cache_pt, map_location="cpu", weights_only=True)
        print(f"[UMT5-Embed] Loaded cached prompt embeddings ({cache_pt})", flush=True)
        return d["pos"], d["neg"]

    t0 = time.time()
    print(f"[UMT5-Embed] Encoding prompts with local UMT5-XXL ({umt5_dir})...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(tok_dir)
    encoder = UMT5EncoderModel.from_pretrained(umt5_dir, torch_dtype=torch.bfloat16).to(device)
    encoder.eval()

    outs = []
    for raw_p in (pos_prompt, neg_prompt):
        cleaned = clean_wan_prompt(raw_p)
        toks = tokenizer(
            [cleaned],
            padding="max_length",
            max_length=512,
            truncation=True,
            add_special_tokens=True,
            return_tensors="pt",
        )
        ids = toks.input_ids.to(device)
        mask = toks.attention_mask.to(device)
        seq_len = int(mask.gt(0).sum(dim=1).long().item())
        hidden = encoder(input_ids=ids, attention_mask=mask).last_hidden_state.clone()
        hidden[:, seq_len:, :] = 0
        outs.append(hidden.cpu())

    del encoder, tokenizer
    gc.collect()
    torch.cuda.empty_cache()
    torch.save({"pos": outs[0], "neg": outs[1]}, cache_pt)
    print(f"[UMT5-Embed] Done in {time.time()-t0:.1f}s (VRAM freed -> {torch.cuda.memory_allocated()/1e6:.1f} MB)", flush=True)
    return outs[0], outs[1]


def load_mp4_pil_frames(mp4_path: str, width: int, height: int, num_frames: int) -> List[Image.Image]:
    cap = cv2.VideoCapture(mp4_path)
    frames = []
    while len(frames) < num_frames:
        ok, bgr = cap.read()
        if not ok:
            break
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if rgb.shape[1] != width or rgb.shape[0] != height:
            rgb = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_AREA)
        frames.append(Image.fromarray(rgb))
    cap.release()
    if len(frames) != num_frames:
        raise RuntimeError(f"Expected {num_frames} frames from {mp4_path}, got {len(frames)}")
    return frames


def write_rgb_mp4(frames: List[np.ndarray], out_path: str, fps: float = 16.0, crf: int = 16):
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
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for fr in frames:
        proc.stdin.write(np.ascontiguousarray(fr).tobytes())
    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed ({rc}) writing {out_path}")


def label_box(rgb: np.ndarray, title: str, accent=(90, 220, 255)) -> np.ndarray:
    out = rgb.copy()
    cv2.rectangle(out, (0, 0), (min(out.shape[1], len(title) * 10 + 24), 28), (14, 18, 26), -1)
    cv2.putText(out, title, (10, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.52, accent, 1, cv2.LINE_AA)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gbuf-dir", default="", help="Single directory with basecolor.mp4, depth.mp4, normal.mp4, metallic.mp4, roughness.mp4")
    ap.add_argument("--gbuf-dirs", nargs="+", default=[], help="Batch mode: multiple G-buffer directories processed in one GPU-resident session")
    ap.add_argument("--out-dir", default="", help="Defaults to each gbuf-dir")
    ap.add_argument("--wan22-dir", default=os.path.join(ROOT_DIR, "models", "Wan2.2-TI2V-5B"))
    ap.add_argument("--nsr-dir", default=os.path.join(ROOT_DIR, "models", "NeuralSRender"))
    ap.add_argument("--umt5-root", default=os.path.join(ROOT_DIR, "models", "Wan2.1-VACE-1.3B-diffusers"))
    ap.add_argument("--width", type=int, default=832)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--num-frames", type=int, default=81)
    ap.add_argument("--fps", type=float, default=16.0)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--cfg-scale", type=float, default=5.0)
    ap.add_argument("--real-lora-alpha", type=float, default=1.0)
    ap.add_argument("--zero-mat", action="store_true", help="Fill metallic & roughness with zeros to test BaseColor+Depth+Normal only")
    ap.add_argument("--sliding-window-size", type=int, default=0)
    ap.add_argument("--sliding-window-stride", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", default="nsrender_full")
    ap.add_argument("--tags", nargs="+", default=[], help="Batch mode: output tags matching --gbuf-dirs")
    ap.add_argument("--skip-compare", action="store_true", help="Skip 4-panel compare MP4 & sheet encoding (faster for bake passes)")
    ap.add_argument("--cpu-offload", action="store_true", help="Force CPU offload for GPUs with <24GB VRAM")
    ap.add_argument(
        "--prompt",
        default=(
            "Realistic high-definition urban driving dashcam and elevated follow-camera footage on a Beijing city street "
            "during a clear winter afternoon, natural daylight with soft overcast sky and realistic road shadows. "
            "A glossy deep blue Tesla Model Y drives smoothly forward along the multi-lane grey asphalt road with crisp white "
            "and yellow lane markings behind a white SUV, while oncoming and parked cars, cyclists, bare winter roadside trees, "
            "parked bicycles, 5-story red and grey brick apartment buildings with ground-floor storefronts, and a distant "
            "pedestrian overpass appear sharp with authentic real-world camera exposure and natural materials."
        ),
    )
    args = ap.parse_args()

    gbuf_dirs = list(args.gbuf_dirs) if args.gbuf_dirs else ([args.gbuf_dir] if args.gbuf_dir else [])
    if not gbuf_dirs:
        raise ValueError("Provide --gbuf-dir or --gbuf-dirs")
    tags = list(args.tags) if args.tags else ([args.tag] if len(gbuf_dirs) == 1 else [f"nsr_{os.path.basename(d)}" for d in gbuf_dirs])
    if len(tags) != len(gbuf_dirs):
        raise ValueError(f"--tags count ({len(tags)}) must match --gbuf-dirs count ({len(gbuf_dirs)})")

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    neg_prompt = (
        "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，"
        "JPEG压缩残留，丑陋的，残缺的，畸形的，静止不动的画面，杂乱的背景，变形的车辆，弯曲的栏杆，3D卡通渲染感"
    )

    # 1. Precompute UMT5-XXL embeddings & immediately unload 11.4GB text encoder (cached by prompt hash!)
    pos_emb, neg_emb = compute_umt5_prompt_embeds(
        args.prompt,
        neg_prompt,
        umt5_dir=os.path.join(args.umt5_root, "text_encoder"),
        tok_dir=os.path.join(args.umt5_root, "tokenizer"),
        device="cuda",
    )

    # 2. Initialize Official NeuralSRender Pipeline ONCE for all passes
    # Avoid pulling training-only `pandas` into .venv (only used by UnifiedDataset.load_metadata for CSV training)
    import importlib.util, types
    if importlib.util.find_spec("pandas") is None and "pandas" not in sys.modules:
        sys.modules["pandas"] = types.ModuleType("pandas")

    from diffsynth.diffusion.base_pipeline import PipelineUnit
    from diffsynth.pipelines.wan_video_contlora_infer import (
        ModelConfig,
        WanVideoPipeline,
        WanVideoUnit_PromptEmbedder,
    )

    class PrecomputedPromptUnit(PipelineUnit):
        def __init__(self):
            super().__init__(
                seperate_cfg=True,
                input_params_posi={"prompt": "prompt", "positive": "positive"},
                input_params_nega={"prompt": "negative_prompt", "positive": "positive"},
                output_params=("context",),
            )

        def process(self, pipe, prompt, positive) -> dict:
            t = prompt.to(device=pipe.device, dtype=pipe.torch_dtype)
            if t.ndim == 2:
                t = t.unsqueeze(0)
            return {"context": t}

    # IMPORTANT: Use POSIX forward slashes so DiffSynth `_parse_model_name` `.split("/")` works cleanly on Windows!
    wan_posix = args.wan22_dir.replace("\\", "/")
    total_vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9 if torch.cuda.is_available() else 0.0
    keep_on_gpu = (not args.cpu_offload) and (total_vram_gb >= 23.0)
    resident_dev = "cuda" if keep_on_gpu else "cpu"
    vram_cfg = {
        "offload_dtype": torch.bfloat16,
        "offload_device": resident_dev,
        "onload_dtype": torch.bfloat16,
        "onload_device": resident_dev,
        "preparing_dtype": torch.bfloat16,
        "preparing_device": "cuda",
        "computation_dtype": torch.bfloat16,
        "computation_device": "cuda",
    }

    t_load = time.time()
    print(f"[NeuralSRender] Loading Wan2.2-TI2V-5B + VAE ONCE (resident={resident_dev}, gpu={total_vram_gb:.1f}GB, passes={len(gbuf_dirs)})...", flush=True)
    pipe = WanVideoPipeline.from_pretrained(
        torch_dtype=torch.bfloat16,
        device="cuda",
        tokenizer_config=None,
        redirect_common_files=False,
        additional_model_configs={"additional_cond_num": 5, "no_clip": True},
        model_configs=[
            ModelConfig(
                model_id="Wan-AI/Wan2.2-TI2V-5B",
                path=[
                    f"{wan_posix}/diffusion_pytorch_model-00001-of-00003-bf16.safetensors",
                    f"{wan_posix}/diffusion_pytorch_model-00002-of-00003-bf16.safetensors",
                    f"{wan_posix}/diffusion_pytorch_model-00003-of-00003-bf16.safetensors",
                ],
                **vram_cfg,
            ),
            ModelConfig(
                model_id="Wan-AI/Wan2.2-TI2V-5B",
                path=f"{wan_posix}/Wan2.2_VAE.pth",
                **vram_cfg,
            ),
        ],
    )

    # Swap PromptEmbedder -> PrecomputedPromptUnit
    pipe.units = [PrecomputedPromptUnit() if isinstance(u, WanVideoUnit_PromptEmbedder) else u for u in pipe.units]
    if args.zero_mat:
        pipe.drop_other_cond_prob = 1.0

    syn_lora = os.path.join(args.nsr_dir, "synthetic_city_lora.safetensors")
    real_lora = os.path.join(args.nsr_dir, "real_dv_lora.safetensors")
    pipe.load_lora_and_patch_embedding(pipe.dit, syn_lora, alpha=1.0)
    if args.real_lora_alpha > 0 and os.path.exists(real_lora):
        pipe.load_lora(pipe.dit, real_lora, alpha=args.real_lora_alpha)

    sw_size = args.sliding_window_size if args.sliding_window_size > 0 else None
    sw_stride = args.sliding_window_stride if args.sliding_window_stride > 0 else None
    print(f"[NeuralSRender] Pipeline ready in {time.time()-t_load:.1f}s (Allocated={torch.cuda.memory_allocated()/1e9:.2f} GB).", flush=True)
    torch.cuda.reset_peak_memory_stats()
    t_batch_all = time.time()

    for p_idx, (gbuf_dir, tag) in enumerate(zip(gbuf_dirs, tags)):
        out_dir = args.out_dir if (args.out_dir and len(gbuf_dirs) == 1) else gbuf_dir
        os.makedirs(out_dir, exist_ok=True)
        bc_frames = load_mp4_pil_frames(os.path.join(gbuf_dir, "basecolor.mp4"), args.width, args.height, args.num_frames)
        dep_frames = load_mp4_pil_frames(os.path.join(gbuf_dir, "depth.mp4"), args.width, args.height, args.num_frames)
        nrm_frames = load_mp4_pil_frames(os.path.join(gbuf_dir, "normal.mp4"), args.width, args.height, args.num_frames)
        if args.zero_mat:
            zero_pil = Image.new("RGB", (args.width, args.height), (0, 0, 0))
            met_frames = [zero_pil.copy() for _ in range(args.num_frames)]
            rgh_frames = [zero_pil.copy() for _ in range(args.num_frames)]
        else:
            met_frames = load_mp4_pil_frames(os.path.join(gbuf_dir, "metallic.mp4"), args.width, args.height, args.num_frames)
            rgh_frames = load_mp4_pil_frames(os.path.join(gbuf_dir, "roughness.mp4"), args.width, args.height, args.num_frames)

        print(f"[NeuralSRender] Pass {p_idx+1}/{len(gbuf_dirs)} ({tag}): {args.steps} steps ({args.num_frames}f @ {args.width}x{args.height})...", flush=True)
        t_infer = time.time()
        video_pils = pipe(
            prompt=pos_emb,
            negative_prompt=neg_emb,
            basecolor_video=bc_frames,
            depth_video=dep_frames,
            normal_video=nrm_frames,
            metallic_video=met_frames,
            roughness_video=rgh_frames,
            height=args.height,
            width=args.width,
            num_frames=args.num_frames,
            seed=args.seed,
            tiled=True,
            tile_size=(30, 52),
            tile_stride=(15, 26),
            cfg_scale=args.cfg_scale,
            sliding_window_size=sw_size,
            sliding_window_stride=sw_stride,
            num_inference_steps=args.steps,
        )
        dt_infer = time.time() - t_infer
        peak_gb = torch.cuda.max_memory_allocated() / 1e9
        out_frames = [np.array(im.convert("RGB")) for im in video_pils]
        out_mp4 = os.path.join(out_dir, f"{tag}_out.mp4")
        write_rgb_mp4(out_frames, out_mp4, fps=args.fps, crf=15)
        print(f"[NeuralSRender] Pass {p_idx+1}/{len(gbuf_dirs)} done in {dt_infer:.1f}s (Peak VRAM: {peak_gb:.2f} GB) -> {out_mp4}", flush=True)
        print(f"PROGRESS_PASS|{p_idx+1}/{len(gbuf_dirs)}|{dt_infer:.1f}", flush=True)

        if not args.skip_compare:
            raw_mp4 = os.path.join(gbuf_dir, "opengl_raw.mp4")
            gt_mp4 = os.path.join(gbuf_dir, "real_4cam_gt.mp4")
            raw_frames = [np.array(im) for im in load_mp4_pil_frames(raw_mp4, args.width, args.height, args.num_frames)] if os.path.exists(raw_mp4) else [np.array(im) for im in bc_frames]
            gt_frames = [np.array(im) for im in load_mp4_pil_frames(gt_mp4, args.width, args.height, args.num_frames)] if os.path.exists(gt_mp4) else raw_frames

            comp_frames = []
            hw, hh = args.width // 2, args.height // 2
            for i in range(args.num_frames):
                g_bc = cv2.resize(np.array(bc_frames[i]), (hw, hh), interpolation=cv2.INTER_AREA)
                g_dp = cv2.resize(np.array(dep_frames[i]), (hw, hh), interpolation=cv2.INTER_AREA)
                g_nm = cv2.resize(np.array(nrm_frames[i]), (hw, hh), interpolation=cv2.INTER_AREA)
                g_rg = cv2.resize(np.array(rgh_frames[i]), (hw, hh), interpolation=cv2.INTER_AREA)
                g_quad = np.vstack([np.hstack([g_bc, g_dp]), np.hstack([g_nm, g_rg])])
                if g_quad.shape[1] != args.width or g_quad.shape[0] != args.height:
                    g_quad = cv2.resize(g_quad, (args.width, args.height), interpolation=cv2.INTER_AREA)

                p1 = label_box(gt_frames[i], "1. F:\\TeslaCam 4-Cam Real GT", (90, 230, 255))
                p2 = label_box(raw_frames[i], "2. 3D Physical Chase Scene (OpenGL)", (160, 245, 140))
                p3 = label_box(g_quad, "3. Exported G-Buffers (BC | Depth | Normal | Rough)", (255, 210, 110))
                p4 = label_box(out_frames[i], f"4. NeuralSRender (Wan2.2-TI2V-5B, {peak_gb:.1f}GB VRAM)", (255, 130, 220))
                comp_frames.append(np.vstack([np.hstack([p1, p2]), np.hstack([p3, p4])]))

            comp_mp4 = os.path.join(out_dir, f"{tag}_4panel_compare.mp4")
            write_rgb_mp4(comp_frames, comp_mp4, fps=args.fps, crf=16)

            sheet_rows = []
            for idx in [0, args.num_frames // 3, (2 * args.num_frames) // 3, args.num_frames - 1]:
                row = np.hstack([
                    label_box(gt_frames[idx], f"Real 4-Cam GT (f={idx})", (90, 230, 255)),
                    label_box(raw_frames[idx], f"3D Chase OpenGL (f={idx})", (160, 245, 140)),
                    label_box(np.array(nrm_frames[idx]), "3D Normal + Depth", (255, 210, 110)),
                    label_box(out_frames[idx], f"NeuralSRender Sim-to-Real (f={idx})", (255, 130, 220)),
                ])
                sheet_rows.append(row)
            sheet_jpg = os.path.join(out_dir, f"{tag}_comparison_sheet.jpg")
            cv2.imwrite(sheet_jpg, cv2.cvtColor(np.vstack(sheet_rows), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
            print(f"[NEURALSRENDER_DONE] Out: {out_mp4} | Compare: {comp_mp4} | Audit: {sheet_jpg}", flush=True)
    print(f"[NEURALSRENDER_BATCH_DONE] {len(gbuf_dirs)} pass(es) in {time.time()-t_batch_all:.1f}s (Peak VRAM: {torch.cuda.max_memory_allocated()/1e9:.2f} GB)", flush=True)


if __name__ == "__main__":
    main()
