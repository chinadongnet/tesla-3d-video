"""
Local RTX PRO 4500 Blackwell Photorealistic Reality View Generator using Wan2.1-VACE-1.3B.

Feeds:
  - Frame 0 locked verbatim to our photorealistic Beijing Jiaoda East Rd anchor (`anchor_frame0.jpg`)
  - Frames 1..N-1 driven strictly by our flicker-free OpenGL exact 3D metric depth video
  - Reference image conditioning (`anchor_frame0.jpg`) reinforcing exact Beijing brick apartments,
    bare winter plane trees, pedestrian overpass, and pearl-white Tesla Model Y across every frame!

Usage:
  .venv\\Scripts\\python.exe scripts\\generate_local_vace.py ^
    --model-dir "models\\Wan2.1-VACE-1.3B-diffusers" ^
    --depth-video "output\\reality_view_kit\\depth_81f_832x480.mp4" ^
    --anchor-img "output\\reality_view_kit\\anchor_frame0.jpg" ^
    --out "output\\reality_view_local_vace_raw.mp4"
"""

import argparse
import os
import time

import cv2
import numpy as np
from PIL import Image
import torch
from diffusers import AutoencoderKLWan, WanVACEPipeline
from diffusers.schedulers.scheduling_unipc_multistep import UniPCMultistepScheduler
from diffusers.utils import export_to_video


def load_depth_frames(video_path: str, width: int, height: int, num_frames: int):
    cap = cv2.VideoCapture(video_path)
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
    while len(frames) < num_frames and frames:
        frames.append(frames[-1].copy())
    return frames[:num_frames]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--depth-video", required=True)
    ap.add_argument("--anchor-img", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--width", type=int, default=832)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--num-frames", type=int, default=81)
    ap.add_argument("--fps", type=int, default=16)
    ap.add_argument("--steps", type=int, default=32)
    ap.add_argument("--guidance", type=float, default=5.0)
    ap.add_argument("--flow-shift", type=float, default=3.0)
    ap.add_argument("--lora", default="")
    ap.add_argument("--lora-scale", type=float, default=0.85)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ego-color", choices=["white", "blue"], default="white")
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    t0 = time.time()
    print(f"[Local-VACE] Loading Wan2.1-VACE-1.3B from {args.model_dir} ...", flush=True)
    vae = AutoencoderKLWan.from_pretrained(args.model_dir, subfolder="vae", torch_dtype=torch.float32)
    pipe = WanVACEPipeline.from_pretrained(args.model_dir, vae=vae, torch_dtype=torch.bfloat16)
    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config, flow_shift=args.flow_shift)
    if args.lora:
        print(f"[Local-VACE] Loading & fusing 4-step LoRA: {args.lora} (scale={args.lora_scale})", flush=True)
        pipe.load_lora_weights(args.lora, adapter_name="distill")
        pipe.fuse_lora(lora_scale=args.lora_scale)
        pipe.unload_lora_weights()
    # CPU offload keeps UMT5-XXL text encoder off VRAM during DiT denoising -> fits comfortably in ~11GB VRAM!
    pipe.enable_model_cpu_offload()
    print(f"[Local-VACE] Pipeline ready in {time.time() - t0:.1f}s", flush=True)

    anchor_pil = Image.open(args.anchor_img).convert("RGB").resize((args.width, args.height), Image.LANCZOS)
    depth_frames = load_depth_frames(args.depth_video, args.width, args.height, args.num_frames)
    assert len(depth_frames) == args.num_frames, f"Expected {args.num_frames} depth frames, got {len(depth_frames)}"

    # Exact VACE First-Frame-Lock + Depth-Conditioned Video Generation:
    #   Frame 0: mask=0 (black -> preserve exact photorealistic anchor_frame0!)
    #   Frames 1..N-1: mask=255 (white -> generate photorealistic frames strictly following OpenGL exact 3D depth!)
    black_mask = Image.new("L", (args.width, args.height), 0)
    white_mask = Image.new("L", (args.width, args.height), 255)
    video_in = [anchor_pil] + depth_frames[1:]
    mask_in = [black_mask] + [white_mask] * (args.num_frames - 1)

    ego_desc = (
        "glossy Deep Blue Metallic Tesla Model Y with dark panoramic glass roof, glowing red LED taillights, silver Tesla emblem, and green Chinese EV rear license plate"
        if args.ego_color == "blue"
        else "pearl-white Tesla Model Y with dark panoramic glass roof and green Chinese EV rear license plate"
    )
    prompt = (
        f"Photorealistic aerial drone follow-cam driving video down Beijing Jiaoda East Road on a cool overcast winter afternoon, "
        f"exact Tesla FSD v15 Reality View quality. The {ego_desc} cruises "
        "smoothly straight forward behind the white Nissan SUV. Oncoming silver and white sedans and electric scooter riders move "
        "naturally along the left lanes; parked sedans remain stationary along the right bike lane; pedestrians walk on the sidewalks. "
        "Authentic 6-story Beijing red-brick and beige apartment buildings with recessed glass balconies, AC outdoor units, iron window grilles, "
        "ground-floor shops, tall bare winter London plane trees arching overhead, distant steel pedestrian overpass, weathered grey asphalt "
        "with faded yellow dashed center line, white lane lines, painted bicycle stencils, soft overcast shadows beneath every vehicle and tire, "
        "natural winter daylight, ultra-stable cinematic footage, sharp details."
    )
    neg_prompt = (
        "cartoon, anime, 3d clay render, low poly, blurry, smeared texture, distorted cars, morphing vehicles, flickering, "
        "HUD text, watermark, floating artifacts, oversaturated, neon glow, jerky camera"
    )

    gen = torch.Generator(device="cuda").manual_seed(args.seed)
    t_gen = time.time()
    print(f"[Local-VACE] Generating {args.num_frames} frames ({args.width}x{args.height} @ {args.fps}fps, {args.steps} steps)...", flush=True)
    out = pipe(
        video=video_in,
        mask=mask_in,
        reference_images=[anchor_pil],
        prompt=prompt,
        negative_prompt=neg_prompt,
        height=args.height,
        width=args.width,
        num_frames=args.num_frames,
        num_inference_steps=args.steps,
        guidance_scale=args.guidance,
        conditioning_scale=1.0,
        generator=gen,
    ).frames[0]

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    export_to_video(out, args.out, fps=args.fps)
    dt_gen = time.time() - t_gen
    print(f"[Local-VACE] DONE in {dt_gen:.1f}s ({args.num_frames / max(dt_gen, 1e-3):.2f} gen_fps, {dt_gen / max(args.num_frames, 1):.2f} s/frame) -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
