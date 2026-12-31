"""
Multi-Control Local Inference Runner for NVIDIA Cosmos-Transfer2.5-2B
on RTX PRO 4500 Blackwell (32 GB VRAM) (`scripts/run_cosmos_transfer25_infer.py`).

Uses our already-installed `diffusers 0.43.0` components with exact math parity
against `diffusers/pipelines/cosmos/pipeline_cosmos2_5_transfer.py`:
  1. Stage 1 (~16 GB peak VRAM, then completely freed):
     - Precomputes & caches `Qwen2.5-VL-7B` normalized multi-layer prompt embeddings
       (`[1, 512, 100352]` BF16) from `models/Cosmos-Transfer2.5-2B/general`.
  2. Stage 2 (AutoencoderKLWan):
     - Builds aligned `depth`, `edge` (merged Canny from BaseColor + Normal), and
       `blur` (bilateral + Gaussian smoothed BaseColor) control videos from the exact
       same `F:\\TeslaCam` 3D chase G-Buffer directory used by NeuralSRender.
     - Encodes control videos with `AutoencoderKLWan` using `(z - latents_mean) / latents_std`.
  3. Stage 3 (~7.6 GB weights, 100% GPU-resident on 32 GB Blackwell):
     - Loads `CosmosTransformer3DModel` + active `CosmosControlNetModel` branches
       (`depth`, `edge`, `blur`) and runs multi-control fusion by summing scaled
       per-block ControlNet residuals.
     - Exact Cosmos CFG formula: `noise_pred = pos + guidance_scale * (pos - neg)`.
     - Decodes output via `AutoencoderKLWan` (with tiling fallback) and saves MP4 +
       JSON metadata + control preview audit sheet.
"""

import argparse
import gc
import hashlib
import json
import os
import subprocess
import sys
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image
import torch
from transformers import AutoTokenizer, Qwen2_5_VLForConditionalGeneration

from diffusers import (
    AutoencoderKLWan,
    CosmosControlNetModel,
    CosmosTransformer3DModel,
    UniPCMultistepScheduler,
)
from diffusers.utils.torch_utils import randn_tensor
from diffusers.video_processor import VideoProcessor

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ["TOKENIZERS_PARALLELISM"] = "false"

DEFAULT_SCENE_PROMPT = (
    "Realistic high-definition urban driving dashcam and elevated follow-camera footage on a Beijing city street "
    "during a clear winter afternoon, natural daylight with soft overcast sky and realistic road shadows. "
    "A glossy deep blue Tesla Model Y drives smoothly forward along the multi-lane grey asphalt road with crisp white "
    "and yellow lane markings behind a white SUV, while oncoming and parked cars, cyclists, bare winter roadside trees, "
    "parked bicycles, 5-story red and grey brick apartment buildings with ground-floor storefronts, and a distant "
    "pedestrian overpass appear sharp with authentic real-world camera exposure and natural materials."
)

DEFAULT_NEGATIVE_PROMPT = (
    "The video captures a series of frames showing ugly scenes, static with no motion, motion blur, over-saturation, "
    "shaky footage, low resolution, grainy texture, pixelated images, poorly lit areas, underexposed and overexposed scenes, "
    "poor color balance, washed out colors, choppy sequences, jerky movements, low frame rate, artifacting, color banding, "
    "unnatural transitions, outdated special effects, fake elements, unconvincing visuals, poorly edited content, jump cuts, "
    "visual noise, and flickering. Overall, the video is of poor quality."
)


def read_mp4_rgb(mp4_path: str, width: int, height: int, num_frames: int) -> List[np.ndarray]:
    cap = cv2.VideoCapture(mp4_path)
    frames = []
    while len(frames) < num_frames:
        ok, bgr = cap.read()
        if not ok:
            break
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if rgb.shape[1] != width or rgb.shape[0] != height:
            rgb = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_AREA)
        frames.append(rgb)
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
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
    for fr in frames:
        proc.stdin.write(np.ascontiguousarray(fr).tobytes())
    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed ({rc}) writing {out_path}")


def label_box(rgb: np.ndarray, title: str, accent=(90, 220, 255)) -> np.ndarray:
    out = rgb.copy()
    cv2.rectangle(out, (0, 0), (min(out.shape[1], len(title) * 9 + 24), 26), (14, 18, 26), -1)
    cv2.putText(out, title, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, accent, 1, cv2.LINE_AA)
    return out


def build_control_videos(
    gbuf_dir: str,
    width: int,
    height: int,
    num_frames: int,
    out_dir: str,
    fps: float,
    save_previews: bool = True,
    edge_source: str = "merged",
    blur_sigma: float = 2.2,
    tag: str = "",
) -> Dict[str, List[np.ndarray]]:
    bc_frames = read_mp4_rgb(os.path.join(gbuf_dir, "basecolor.mp4"), width, height, num_frames)
    dep_frames = read_mp4_rgb(os.path.join(gbuf_dir, "depth.mp4"), width, height, num_frames)
    nrm_frames = read_mp4_rgb(os.path.join(gbuf_dir, "normal.mp4"), width, height, num_frames)

    edge_frames: List[np.ndarray] = []
    blur_frames: List[np.ndarray] = []
    for bc_rgb, nrm_rgb in zip(bc_frames, nrm_frames):
        bc_bgr = cv2.cvtColor(bc_rgb, cv2.COLOR_RGB2BGR)
        nrm_bgr = cv2.cvtColor(nrm_rgb, cv2.COLOR_RGB2BGR)

        if edge_source == "normal":
            e_merged = cv2.Canny(nrm_bgr, 100, 220)
        elif edge_source == "basecolor":
            e_merged = cv2.Canny(bc_bgr, 100, 200)
        else:
            e_bc = cv2.Canny(bc_bgr, 80, 180)
            e_nrm = cv2.Canny(nrm_bgr, 60, 140)
            e_merged = np.maximum(e_bc, e_nrm)
        edge_frames.append(np.repeat(e_merged[:, :, None], 3, axis=2))

        # Bilateral + Gaussian smoothed BaseColor ("vis/blur" control preserves true car/facade color without OpenGL aliasing)
        sm = cv2.bilateralFilter(bc_rgb, d=11, sigmaColor=85, sigmaSpace=85)
        if blur_sigma > 0:
            sm = cv2.GaussianBlur(sm, (0, 0), sigmaX=blur_sigma)
        blur_frames.append(sm)

    if save_previews:
        sfx = f"_{edge_source}_s{blur_sigma:.1f}" if tag else ""
        edge_mp4 = os.path.join(out_dir, f"cosmos_control_edge_{num_frames}f{sfx}.mp4")
        blur_mp4 = os.path.join(out_dir, f"cosmos_control_blur_{num_frames}f{sfx}.mp4")
        if not os.path.exists(edge_mp4):
            write_rgb_mp4(edge_frames, edge_mp4, fps=fps, crf=16)
        if not os.path.exists(blur_mp4):
            write_rgb_mp4(blur_frames, blur_mp4, fps=fps, crf=16)

    return {
        "depth": dep_frames,
        "edge": edge_frames,
        "blur": blur_frames,
        "basecolor": bc_frames,
    }


@torch.no_grad()
def compute_qwen25_vl_prompt_embeds(
    pos_prompt: str,
    neg_prompt: str,
    general_dir: str,
    max_sequence_length: int = 512,
    device: str = "cuda",
) -> Tuple[torch.Tensor, torch.Tensor]:
    cache_dir = os.path.dirname(os.path.abspath(general_dir))
    key = hashlib.sha256(f"{max_sequence_length}|||{pos_prompt}|||{neg_prompt}".encode("utf-8")).hexdigest()[:16]
    cache_pt = os.path.join(cache_dir, f"_prompt_emb_{key}.pt")
    if os.path.exists(cache_pt):
        d = torch.load(cache_pt, map_location="cpu", weights_only=True)
        print(f"[Qwen2.5-VL] Loaded cached prompt embeddings: {cache_pt} shape={tuple(d['pos'].shape)}", flush=True)
        return d["pos"], d["neg"]

    t0 = time.time()
    tok_dir = os.path.join(general_dir, "tokenizer")
    enc_dir = os.path.join(general_dir, "text_encoder")
    print(f"[Qwen2.5-VL] Loading text encoder from {enc_dir} (BF16)...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(tok_dir, local_files_only=True)
    text_encoder = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        enc_dir,
        torch_dtype=torch.bfloat16,
        local_files_only=True,
    ).to(device)
    text_encoder.eval()

    outs = []
    for label, prompt_text in (("pos", pos_prompt), ("neg", neg_prompt)):
        conversations = [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a helpful assistant who will provide prompts to an image generator.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": prompt_text,
                    }
                ],
            },
        ]
        input_ids = tokenizer.apply_chat_template(
            conversations,
            tokenize=True,
            add_generation_prompt=False,
            add_vision_id=False,
            max_length=max_sequence_length,
            truncation=True,
            padding="max_length",
        )
        if not isinstance(input_ids, list) and "input_ids" in input_ids:
            input_ids = input_ids["input_ids"]
        input_ids_t = torch.LongTensor(input_ids).unsqueeze(0).to(device)

        outputs = text_encoder(input_ids_t, output_hidden_states=True)
        hidden_states = outputs.hidden_states
        # Match pipeline_cosmos2_5_transfer.py lines 280-290 EXACTLY: normalize layers 1..L, concat along dim=-1
        norm_cpu = []
        for layer_idx in range(1, len(hidden_states)):
            hs = hidden_states[layer_idx].float()
            mean = hs.mean(dim=-1, keepdim=True)
            std = hs.std(dim=-1, keepdim=True)
            norm_hs = ((hs - mean) / (std + 1e-8)).to(dtype=torch.bfloat16).cpu()
            norm_cpu.append(norm_hs)
        del outputs, hidden_states
        emb = torch.cat(norm_cpu, dim=-1)  # [1, 512, 100352] BF16
        del norm_cpu
        print(f"  [{label}] embed shape={tuple(emb.shape)} dtype={emb.dtype} finite={bool(torch.isfinite(emb).all())}", flush=True)
        outs.append(emb)

    del text_encoder, tokenizer
    gc.collect()
    torch.cuda.empty_cache()
    torch.save({"pos": outs[0], "neg": outs[1]}, cache_pt)
    print(
        f"[Qwen2.5-VL] Cached & unloaded in {time.time() - t0:.1f}s "
        f"(VRAM allocated -> {torch.cuda.memory_allocated() / 1e6:.1f} MB)",
        flush=True,
    )
    return outs[0], outs[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gbuf-dir", default=os.path.join(ROOT_DIR, "output", "neuralsrender_poc", "832x480_81f_camera"))
    ap.add_argument("--out-dir", default=os.path.join(ROOT_DIR, "output", "cosmos_transfer25_poc", "832x480_81f"))
    ap.add_argument("--cosmos-dir", default=os.path.join(ROOT_DIR, "models", "Cosmos-Transfer2.5-2B"))
    ap.add_argument("--width", type=int, default=832)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--num-frames", type=int, default=81)
    ap.add_argument("--fps", type=float, default=16.0)
    ap.add_argument("--steps", type=int, default=36)
    ap.add_argument("--guidance-scale", type=float, default=3.0)
    ap.add_argument("--depth-scale", type=float, default=0.50)
    ap.add_argument("--edge-scale", type=float, default=0.50)
    ap.add_argument("--blur-scale", type=float, default=0.55)
    ap.add_argument("--edge-source", choices=["merged", "normal", "basecolor"], default="merged")
    ap.add_argument("--blur-sigma", type=float, default=2.2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", default="cosmos_jiaoda_81f")
    ap.add_argument("--prompt", default=DEFAULT_SCENE_PROMPT)
    ap.add_argument("--negative-prompt", default=DEFAULT_NEGATIVE_PROMPT)
    ap.add_argument("--max-sequence-length", type=int, default=512)
    args = ap.parse_args()

    assert args.width % 16 == 0 and args.height % 16 == 0, "width & height must be divisible by 16"
    assert (args.num_frames - 1) % 4 == 0, f"num_frames ({args.num_frames}) must satisfy 4n + 1"

    active_specs = []
    if args.depth_scale > 0.0:
        active_specs.append(("depth", args.depth_scale))
    if args.edge_scale > 0.0:
        active_specs.append(("edge", args.edge_scale))
    if args.blur_scale > 0.0:
        active_specs.append(("blur", args.blur_scale))
    if not active_specs:
        raise ValueError("At least one of --depth-scale, --edge-scale, --blur-scale must be > 0!")

    os.makedirs(args.out_dir, exist_ok=True)
    general_dir = os.path.join(args.cosmos_dir, "general")
    device = "cuda"

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.cuda.reset_peak_memory_stats()
    t_total = time.time()

    print(
        f"[Cosmos-Transfer2.5] tag={args.tag} {args.width}x{args.height}x{args.num_frames}f "
        f"steps={args.steps} gs={args.guidance_scale} controls={active_specs} seed={args.seed}",
        flush=True,
    )

    # 1. Precompute & cache Qwen2.5-VL-7B prompt embeddings, then completely free 15GB VRAM
    pos_emb_cpu, neg_emb_cpu = compute_qwen25_vl_prompt_embeds(
        args.prompt,
        args.negative_prompt,
        general_dir=general_dir,
        max_sequence_length=args.max_sequence_length,
        device=device,
    )

    # 2. Prepare aligned multi-control videos from the exact same 3D G-Buffer inputs
    print("[Controls] Extracting depth / edge (BaseColor+Normal Canny) / blur (vis)...", flush=True)
    ctrl_rgb = build_control_videos(
        args.gbuf_dir, args.width, args.height, args.num_frames, args.out_dir, args.fps,
        save_previews=True, edge_source=args.edge_source, blur_sigma=args.blur_sigma, tag=args.tag,
    )

    # 3. Stage 2: Load AutoencoderKLWan & encode active control videos
    t_vae = time.time()
    vae = AutoencoderKLWan.from_pretrained(
        os.path.join(general_dir, "vae"),
        torch_dtype=torch.bfloat16,
        local_files_only=True,
    ).to(device)
    vae.eval()
    if hasattr(vae, "enable_tiling"):
        vae.enable_tiling()

    vae_scale_temporal = 2 ** sum(vae.temperal_downsample)
    vae_scale_spatial = 2 ** len(vae.temperal_downsample)
    video_processor = VideoProcessor(vae_scale_factor=vae_scale_spatial)
    latents_mean = torch.tensor(vae.config.latents_mean, device=device, dtype=torch.bfloat16).view(1, vae.config.z_dim, 1, 1, 1)
    latents_std = torch.tensor(vae.config.latents_std, device=device, dtype=torch.bfloat16).view(1, vae.config.z_dim, 1, 1, 1)

    generator = torch.Generator(device=device).manual_seed(args.seed)
    controls_latents_map: Dict[str, torch.Tensor] = {}

    with torch.no_grad():
        for name, _ in active_specs:
            pils = [Image.fromarray(fr) for fr in ctrl_rgb[name]]
            vid_t = video_processor.preprocess_video(pils, args.height, args.width).to(device=device, dtype=torch.bfloat16)
            # Match pipeline_cosmos2_5_transfer.py: sample(generator) then normalize by (z - mean) / std
            z = vae.encode(vid_t).latent_dist.sample(generator)
            z = ((z - latents_mean) / latents_std).to(dtype=torch.bfloat16)
            controls_latents_map[name] = z
            print(f"  [VAE-Encode] {name:5s}: in={tuple(vid_t.shape)} -> lat={tuple(z.shape)} std={float(z.float().std()):.3f}", flush=True)
            del vid_t

        # Encode zero prev_output for chunk_idx=0 (exact prepare_latents parity with num_cond_latent_frames=0)
        T_lat = (args.num_frames - 1) // vae_scale_temporal + 1
        H_lat = args.height // vae_scale_spatial
        W_lat = args.width // vae_scale_spatial
        cond_latent = torch.zeros((1, 16, T_lat, H_lat, W_lat), device=device, dtype=torch.float32)

    # Offload VAE to CPU during denoising
    vae.to("cpu")
    torch.cuda.empty_cache()
    print(f"[VAE] Encoded controls in {time.time() - t_vae:.1f}s (offloaded to CPU)", flush=True)

    # 4. Stage 3: Load CosmosTransformer3DModel + active CosmosControlNetModels + UniPCMultistepScheduler
    t_load = time.time()
    scheduler = UniPCMultistepScheduler.from_pretrained(os.path.join(general_dir, "scheduler"), local_files_only=True)
    transformer = CosmosTransformer3DModel.from_pretrained(
        os.path.join(general_dir, "transformer"),
        torch_dtype=torch.bfloat16,
        local_files_only=True,
    ).to(device)
    transformer.eval()

    controlnets: List[Tuple[str, CosmosControlNetModel, float]] = []
    for name, scale in active_specs:
        cn_dir = os.path.join(args.cosmos_dir, f"controlnet_{name}")
        cn = CosmosControlNetModel.from_pretrained(
            cn_dir,
            torch_dtype=torch.bfloat16,
            local_files_only=True,
        ).to(device)
        cn.eval()
        controlnets.append((name, cn, float(scale)))

    print(
        f"[Load] Transformer + {len(controlnets)} ControlNets loaded in {time.time() - t_load:.1f}s "
        f"(VRAM={torch.cuda.memory_allocated() / 1e9:.2f} GB)",
        flush=True,
    )

    # 5. Prepare conditioning tensors
    pos_emb = pos_emb_cpu.to(device=device, dtype=torch.bfloat16)
    neg_emb = neg_emb_cpu.to(device=device, dtype=torch.bfloat16)
    if getattr(transformer.config, "img_context_dim_in", None):
        img_ctx = torch.zeros(
            1,
            transformer.config.img_context_num_tokens,
            transformer.config.img_context_dim_in,
            device=device,
            dtype=torch.bfloat16,
        )
        pos_cond = (pos_emb, img_ctx)
        neg_cond = (neg_emb, img_ctx)
    else:
        pos_cond = pos_emb
        neg_cond = neg_emb

    latents = randn_tensor((1, 16, T_lat, H_lat, W_lat), generator=generator, device=device, dtype=torch.float32)
    cond_mask = torch.zeros((1, 1, T_lat, H_lat, W_lat), device=device, dtype=torch.bfloat16)
    cond_indicator = torch.zeros((1, 1, T_lat, 1, 1), device=device, dtype=torch.float32)
    cond_timestep = torch.ones_like(cond_indicator) * 0.1
    padding_mask = torch.zeros((1, 1, args.height, args.width), device=device, dtype=torch.bfloat16)
    gt_velocity = torch.zeros_like(latents)

    do_cfg = args.guidance_scale > 1.0
    scheduler.set_timesteps(args.steps, device=device)
    timesteps = scheduler.timesteps

    t_denoise = time.time()
    print(f"[Denoise] Running {len(timesteps)} UniPC steps (CFG={args.guidance_scale}, do_cfg={do_cfg})...", flush=True)
    with torch.no_grad():
        for i, t in enumerate(timesteps):
            sigma_t = torch.tensor(scheduler.sigmas[i].item(), device=device, dtype=torch.bfloat16).unsqueeze(0)
            in_latents = (cond_mask * cond_latent + (1.0 - cond_mask) * latents).to(torch.bfloat16)
            in_timestep = (cond_indicator * cond_timestep + (1.0 - cond_indicator) * sigma_t).to(torch.bfloat16)

            # Positive Multi-ControlNet forward (sum scaled block residuals across active branches)
            fused_blocks = None
            for name, cn, scale in controlnets:
                cn_out = cn(
                    controls_latents=controls_latents_map[name],
                    latents=in_latents,
                    timestep=in_timestep,
                    encoder_hidden_states=pos_cond,
                    condition_mask=cond_mask,
                    conditioning_scale=scale,
                    padding_mask=padding_mask,
                    return_dict=False,
                )[0]
                if fused_blocks is None:
                    fused_blocks = list(cn_out)
                else:
                    fused_blocks = [a + b for a, b in zip(fused_blocks, cn_out)]

            noise_pred_pos = transformer(
                hidden_states=in_latents,
                timestep=in_timestep,
                encoder_hidden_states=pos_cond,
                block_controlnet_hidden_states=fused_blocks,
                condition_mask=cond_mask,
                padding_mask=padding_mask,
                return_dict=False,
            )[0]
            noise_pred_pos = gt_velocity + noise_pred_pos * (1.0 - cond_mask)

            if do_cfg:
                fused_blocks_neg = None
                for name, cn, scale in controlnets:
                    cn_out_neg = cn(
                        controls_latents=controls_latents_map[name],
                        latents=in_latents,
                        timestep=in_timestep,
                        encoder_hidden_states=neg_cond,
                        condition_mask=cond_mask,
                        conditioning_scale=scale,
                        padding_mask=padding_mask,
                        return_dict=False,
                    )[0]
                    if fused_blocks_neg is None:
                        fused_blocks_neg = list(cn_out_neg)
                    else:
                        fused_blocks_neg = [a + b for a, b in zip(fused_blocks_neg, cn_out_neg)]

                noise_pred_neg = transformer(
                    hidden_states=in_latents,
                    timestep=in_timestep,
                    encoder_hidden_states=neg_cond,
                    block_controlnet_hidden_states=fused_blocks_neg,
                    condition_mask=cond_mask,
                    padding_mask=padding_mask,
                    return_dict=False,
                )[0]
                noise_pred_neg = gt_velocity + noise_pred_neg * (1.0 - cond_mask)
                # EXACT Cosmos2_5_TransferPipeline line 958 CFG formula!
                noise_pred = noise_pred_pos + args.guidance_scale * (noise_pred_pos - noise_pred_neg)
            else:
                noise_pred = noise_pred_pos

            latents = scheduler.step(noise_pred, t, latents, return_dict=False)[0]
            if (i + 1) % 6 == 0 or i == 0 or i == len(timesteps) - 1:
                finite = bool(torch.isfinite(latents).all())
                print(
                    f"  [Step {i+1:2d}/{len(timesteps)}] t={float(t):.1f} sigma={float(scheduler.sigmas[i]):.4f} "
                    f"std={float(latents.std()):.3f} finite={finite} elapsed={time.time()-t_denoise:.1f}s",
                    flush=True,
                )
                if not finite:
                    raise RuntimeError(f"Non-finite latents detected at step {i+1}!")

    denoise_sec = time.time() - t_denoise
    peak_vram_gb = torch.cuda.max_memory_allocated() / 1e9

    # 6. Free Transformer/ControlNets and decode latents on GPU
    del transformer, controlnets, pos_emb, neg_emb, pos_cond, neg_cond, controls_latents_map
    gc.collect()
    torch.cuda.empty_cache()

    t_dec = time.time()
    vae.to(device)
    with torch.no_grad():
        dec_lat = latents.to(dtype=torch.bfloat16) * latents_std + latents_mean
        video_out = vae.decode(dec_lat, return_dict=False)[0]  # [1, 3, T, H, W] in [-1, 1]
    video_np = video_out[0].float().clamp(-1.0, 1.0).permute(1, 2, 3, 0).cpu().numpy()
    out_frames = [((fr * 0.5 + 0.5) * 255.0).round().astype(np.uint8) for fr in video_np]
    out_frames = out_frames[: args.num_frames]
    vae.to("cpu")
    del vae
    torch.cuda.empty_cache()
    print(f"[VAE-Decode] {len(out_frames)} frames in {time.time() - t_dec:.1f}s", flush=True)

    # 7. Save output MP4 + diagnostic 4-panel compare + metadata JSON
    out_mp4 = os.path.join(args.out_dir, f"{args.tag}_out.mp4")
    write_rgb_mp4(out_frames, out_mp4, fps=args.fps, crf=16)

    gt_frames = read_mp4_rgb(os.path.join(args.gbuf_dir, "real_4cam_gt.mp4"), args.width, args.height, args.num_frames)
    bc_frames = ctrl_rgb["basecolor"]
    dep_frames = ctrl_rgb["depth"]
    edge_frames = ctrl_rgb["edge"]

    sample_idxs = sorted(list({0, args.num_frames // 3, (2 * args.num_frames) // 3, args.num_frames - 1}))
    sheet_rows = []
    for si in sample_idxs:
        # Compact edge+depth composite panel
        ed_vis = np.stack([
            dep_frames[si][:, :, 0],
            np.clip(dep_frames[si][:, :, 0].astype(np.int32) * 0.6 + edge_frames[si][:, :, 0].astype(np.int32), 0, 255).astype(np.uint8),
            edge_frames[si][:, :, 0],
        ], axis=-1)
        row = np.hstack([
            label_box(gt_frames[si], f"Real 4-Cam GT (f={si})"),
            label_box(bc_frames[si], f"3D BaseColor (f={si})"),
            label_box(ed_vis, f"Depth+Edge Ctrl (f={si})"),
            label_box(out_frames[si], f"Cosmos-T2.5 [{args.tag}] (f={si})", accent=(120, 255, 160)),
        ])
        sheet_rows.append(row)
    sheet_jpg = os.path.join(args.out_dir, f"{args.tag}_sheet.jpg")
    cv2.imwrite(sheet_jpg, cv2.cvtColor(np.vstack(sheet_rows), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 94])

    total_sec = time.time() - t_total
    meta = {
        "tag": args.tag,
        "width": args.width,
        "height": args.height,
        "num_frames": args.num_frames,
        "fps": args.fps,
        "steps": args.steps,
        "guidance_scale": args.guidance_scale,
        "depth_scale": args.depth_scale,
        "edge_scale": args.edge_scale,
        "blur_scale": args.blur_scale,
        "seed": args.seed,
        "denoise_sec": round(denoise_sec, 2),
        "total_sec": round(total_sec, 2),
        "peak_vram_gb": round(peak_vram_gb, 2),
        "out_mp4": out_mp4,
        "sheet_jpg": sheet_jpg,
    }
    meta_json = os.path.join(args.out_dir, f"{args.tag}_meta.json")
    with open(meta_json, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    print(
        f"[COSMOS_OK] {out_mp4} | sheet={sheet_jpg} | denoise={denoise_sec:.1f}s "
        f"total={total_sec:.1f}s peak_vram={peak_vram_gb:.2f} GB",
        flush=True,
    )


if __name__ == "__main__":
    main()
