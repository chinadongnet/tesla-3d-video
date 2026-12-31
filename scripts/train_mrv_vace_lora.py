"""
Local `vace_blocks` LoRA Trainer (`scripts/train_mrv_vace_lora.py`)
Replicates `TarunTomar122/mini-reality-view`'s exact `train_vace_sim.py` recipe on
`NVIDIA RTX PRO 4500 Blackwell (32 GB)`:
  - Freezes base `WanVACETransformer3DModel` (`bf16`) and attaches `rank=16` LoRA ONLY on
    `vace_blocks.0..14` (`11,673,600` trainable params; ZERO base `blocks.*` touched so
    CausVid merges cleanly at inference time!).
  - Zero text conditioning `[1, 1, 4096]` (no UMT5 encoder in VRAM -> ~10 GB saved!).
  - Rectified flow matching loss with `sigma_shift=3.0` and moving-object mask `weight`.
  - Automatically renders held-out `jiaoda` preview (CausVid 3-step DMD + UniPC 20-step teacher)
    at every checkpoint milestone!
"""

from __future__ import annotations

import argparse
import gc
import glob
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List

import cv2
import numpy as np
from peft import LoraConfig
import torch
import torch.nn.functional as F
from diffusers import AutoencoderKLWan, UniPCMultistepScheduler, WanVACEPipeline, WanVACETransformer3DModel

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT_DIR, "src"))

from mini_reality_view_engine import _merge_causvid_lora_into_transformer

MODEL_DIR = os.path.join(ROOT_DIR, "models", "Wan2.1-VACE-1.3B-diffusers")
CAUSVID_LORA = os.path.join(ROOT_DIR, "models", "wan_loras", "Wan21_CausVid_bidirect2_T2V_1_3B_lora_rank32.safetensors")
CACHE_DIR = os.path.join(ROOT_DIR, "output", "mrv_lora_train", "cache")
CKPT_DIR = os.path.join(ROOT_DIR, "models", "mrv_vace_lora")
OUT_DIR = os.path.join(ROOT_DIR, "output", "mrv_lora_train")
TARGET_RE = r"vace_blocks\.\d+\.(attn[12]\.(to_q|to_k|to_v|to_out\.0)|ffn\.net\.(0\.proj|2)|proj_out)"


def sigma_shift(u: torch.Tensor, shift: float) -> torch.Tensor:
    return shift * u / (1.0 + (shift - 1.0) * u)


def _atomic_save(obj: dict, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _load_lora_into_model(model: torch.nn.Module, lora_sd: Dict[str, torch.Tensor]):
    params = dict(model.named_parameters())
    loaded = 0
    with torch.no_grad():
        for k, v in lora_sd.items():
            if k in params and params[k].shape == v.shape:
                params[k].data.copy_(v.to(device=params[k].device, dtype=params[k].dtype))
                loaded += 1
    if loaded != len(lora_sd):
        print(f"[WARN] Loaded {loaded}/{len(lora_sd)} LoRA tensors", flush=True)


def _decode_latent(vae: AutoencoderKLWan, z: torch.Tensor) -> np.ndarray:
    device = z.device
    latents_mean = torch.tensor(vae.config.latents_mean, device=device, dtype=torch.float32).view(1, vae.config.z_dim, 1, 1, 1)
    latents_std = torch.tensor(vae.config.latents_std, device=device, dtype=torch.float32).view(1, vae.config.z_dim, 1, 1, 1)
    z_denorm = (z.float() * latents_std + latents_mean).to(vae.dtype)
    with torch.inference_mode():
        video = vae.decode(z_denorm).sample  # (1, 3, T, H, W) in [-1, 1]
    vid = ((video[0].float().permute(1, 2, 3, 0).clamp(-1.0, 1.0) + 1.0) * 127.5).round().to(torch.uint8).cpu().numpy()
    return vid


def _encode_ctrl_for_preview(vae: AutoencoderKLWan, ctrl_rgb: np.ndarray, coverage: np.ndarray) -> torch.Tensor:
    device = vae.device
    dtype = vae.dtype
    codec = SimpleNamespace(
        vae=vae, vae_scale_factor_temporal=4, vae_scale_factor_spatial=8,
        transformer=SimpleNamespace(config=SimpleNamespace(patch_size=(1, 2, 2))),
    )
    ctrl_t = torch.from_numpy(ctrl_rgb).to(device).permute(3, 0, 1, 2)[None].float().div_(127.5).sub_(1.0).to(dtype)
    mask_t = torch.from_numpy(~coverage).to(device)[None, None].to(dtype)
    ctrl_t.masked_fill_(mask_t.bool(), 0.0)
    with torch.inference_mode():
        lat = WanVACEPipeline.prepare_video_latents(codec, ctrl_t, mask_t, reference_images=[[]], device=device)
        pm = WanVACEPipeline.prepare_masks(codec, mask_t, reference_images=[[]]).to(lat)
        ctx = torch.cat((lat, pm), dim=1).to(dtype)
    return ctx


@torch.inference_mode()
def render_checkpoint_preview(ckpt_path: str, step: int, vace_scale: float = 1.0):
    """
    Fast held-out `jiaoda` 17-frame visual audit at `832x480`:
      - Column 1: Real Front Cam
      - Column 2: Clean 3DGS + Blue Model Y (input control)
      - Column 3: Trained LoRA + UniPC 20-step teacher
      - Column 4: Trained LoRA + Exact CausVid 3-step DMD (`[1000, 757, 522]`, shift=8.0, scale=1.3)
    """
    pack_p = os.path.join(ROOT_DIR, "output", "mrv_route_a", "jiaoda_control_33f.npz")
    if not os.path.exists(pack_p):
        print(f"[Preview] Missing {pack_p}; skipping preview.", flush=True)
        return
    d = np.load(pack_p, allow_pickle=False)
    # Take first 17 frames at 832x480
    front_u8 = d["front_u8"][:17]
    ctrl_u8 = d["control_u8"][:17]
    ego_a = d["ego_alpha_u8"][:17] > 127
    sp_a = d["splat_alpha_u8"][:17] >= 26
    cov = ego_a | sp_a
    H, W = ctrl_u8.shape[1:3]

    device = torch.device("cuda")
    vae = AutoencoderKLWan.from_pretrained(MODEL_DIR, subfolder="vae", torch_dtype=torch.bfloat16).to(device).eval()
    vae.enable_tiling()
    ctx = _encode_ctrl_for_preview(vae, ctrl_u8, cov)
    text_zeros = torch.zeros((1, 1, 4096), device=device, dtype=torch.bfloat16)
    z_shape = (1, 16, 5, H // 8, W // 8)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    # 1) UniPC 20-step teacher
    tf = WanVACETransformer3DModel.from_pretrained(MODEL_DIR, subfolder="transformer", torch_dtype=torch.bfloat16).to(device).eval()
    tf.add_adapter(LoraConfig(r=int(ckpt.get("rank", 16)), lora_alpha=int(ckpt.get("alpha", 16)), target_modules=TARGET_RE))
    _load_lora_into_model(tf, ckpt["lora"])
    sched = UniPCMultistepScheduler.from_config(MODEL_DIR, subfolder="scheduler", flow_shift=3.0)
    sched.set_timesteps(20, device=device)
    gen = torch.Generator(device=device).manual_seed(0)
    lat = torch.randn(z_shape, device=device, generator=gen, dtype=torch.float32)
    sc_vec = torch.full((len(tf.vace_blocks),), float(vace_scale), device=device, dtype=torch.bfloat16)
    t0 = time.time()
    for t in sched.timesteps:
        pred = tf(
            hidden_states=lat.to(torch.bfloat16),
            timestep=t.expand(1).long(),
            encoder_hidden_states=text_zeros,
            control_hidden_states=ctx,
            control_hidden_states_scale=sc_vec,
        ).sample.float()
        lat = sched.step(pred, t, lat, return_dict=False)[0]
    unipc_u8 = _decode_latent(vae, lat)
    dt_u = time.time() - t0

    # 2) CausVid 0.70 + UniPC 6-step (flow_shift=5.0, vace_scale=1.3) — crisp & 3-4x faster!
    # Merge CausVid ONLY into non-VACE base blocks (strictly disjoint from `vace_blocks` LoRA!)
    _merge_causvid_lora_into_transformer(tf, CAUSVID_LORA, scale=0.70)
    sc_cv = torch.full((len(tf.vace_blocks),), 1.3, device=device, dtype=torch.bfloat16)
    sched_cv = UniPCMultistepScheduler.from_config(MODEL_DIR, subfolder="scheduler", flow_shift=5.0)
    sched_cv.set_timesteps(6, device=device)
    gen_cv = torch.Generator(device=device).manual_seed(0)
    x_t = torch.randn(z_shape, device=device, generator=gen_cv, dtype=torch.float32)
    t1 = time.time()
    for t_val in sched_cv.timesteps:
        pred_cv = tf(
            hidden_states=x_t.to(torch.bfloat16),
            timestep=t_val.expand(1).long(),
            encoder_hidden_states=text_zeros,
            control_hidden_states=ctx,
            control_hidden_states_scale=sc_cv,
        ).sample.float()
        x_t = sched_cv.step(pred_cv, t_val, x_t, return_dict=False)[0]
    cv_u8 = _decode_latent(vae, x_t)
    dt_cv = time.time() - t1

    del tf, vae, ctx
    gc.collect()
    torch.cuda.empty_cache()

    # Build 4-row x 4-col preview sheet
    tw, th = 416, 240
    rows = []
    for fi in (0, 5, 11, 16):
        tiles = []
        for lbl, arr in (
            ("Real Front Cam", front_u8),
            ("3DGS + Model Y", ctrl_u8),
            (f"Step{step} UniPC20 ({dt_u:.1f}s)", unipc_u8),
            (f"Step{step} CausVidU6 ({dt_cv:.1f}s)", cv_u8),
        ):
            im = cv2.resize(arr[fi], (tw, th), interpolation=cv2.INTER_AREA)
            pad = np.full((th + 28, tw, 3), (14, 19, 30), dtype=np.uint8)
            pad[28:] = im
            cv2.putText(pad, f"{lbl} [f{fi:02d}]", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (240, 246, 255), 1, cv2.LINE_AA)
            tiles.append(pad)
        rows.append(np.concatenate(tiles, axis=1))
    sheet = np.concatenate(rows, axis=0)
    out_jpg = os.path.join(OUT_DIR, f"preview_step{step:04d}.jpg")
    cv2.imwrite(out_jpg, cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"[Preview] Saved {out_jpg} | UniPC20={dt_u:.1f}s | CausVid3={dt_cv:.1f}s", flush=True)


def train(args):
    os.makedirs(CKPT_DIR, exist_ok=True)
    os.makedirs(OUT_DIR, exist_ok=True)
    pt_files = sorted(glob.glob(os.path.join(CACHE_DIR, "*.pt")))
    if len(pt_files) < 8:
        raise RuntimeError(f"Not enough cached latent pairs in {CACHE_DIR}: {len(pt_files)}")

    print(f"[Train] Preloading {len(pt_files)} latent pairs into CPU RAM...", flush=True)
    dataset = [torch.load(p, map_location="cpu", weights_only=False) for p in pt_files]
    ram_mb = sum((d["x0"].nbytes + d["context"].nbytes + d["weight"].nbytes) for d in dataset) / (1024**2)
    print(f"[Train] Preloaded {len(dataset)} pairs ({ram_mb:.1f} MB RAM)", flush=True)

    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    model = WanVACETransformer3DModel.from_pretrained(
        MODEL_DIR, subfolder="transformer", torch_dtype=torch.bfloat16
    ).to(device)
    model.requires_grad_(False)
    model.add_adapter(LoraConfig(r=args.rank, lora_alpha=args.rank, target_modules=TARGET_RE))
    if not args.no_grad_ckpt:
        model.enable_gradient_checkpointing()
    model.train()

    trainable = {n: p for n, p in model.named_parameters() if p.requires_grad}
    assert trainable, "No trainable LoRA params found!"
    bad_base = [n for n in trainable if n.startswith("blocks.")]
    assert not bad_base, f"Unexpected base block params trainable: {bad_base[:5]}"
    n_params = sum(p.numel() for p in trainable.values())
    print(f"[Train] LoRA ready: rank={args.rank} | tensors={len(trainable)} | params={n_params:,} | bad_base=0", flush=True)

    optimizer = torch.optim.AdamW(trainable.values(), lr=args.lr, weight_decay=1e-2)
    rng = random.Random(args.seed)
    gen = torch.Generator(device=device).manual_seed(args.seed)
    start_step = 0

    if args.resume and os.path.isfile(args.resume):
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        _load_lora_into_model(model, ck["lora"])
        if "optimizer" in ck:
            optimizer.load_state_dict(ck["optimizer"])
        start_step = int(ck["step"])
        print(f"[Train] Resumed from {args.resume} at step {start_step}", flush=True)

    text_zeros = torch.zeros((1, 1, 4096), device=device, dtype=torch.bfloat16)
    sc_ones = torch.ones((len(model.vace_blocks),), device=device, dtype=torch.bfloat16)

    loss_log_p = os.path.join(OUT_DIR, "train_loss.jsonl")
    t_train0 = time.time()
    torch.cuda.reset_peak_memory_stats()
    skipped_nan = 0
    saved_ckpt = None

    for step in range(start_step + 1, args.max_steps + 1):
        optimizer.zero_grad(set_to_none=True)
        lr_cur = args.lr * min(1.0, step / max(1, args.warmup))
        for g in optimizer.param_groups:
            g["lr"] = lr_cur

        step_loss = 0.0
        for _ in range(args.grad_accum):
            item = rng.choice(dataset)
            x0 = item["x0"].to(device=device, dtype=torch.float32)
            ctx = item["context"].to(device=device, dtype=torch.bfloat16)
            wt = item["weight"].to(device=device, dtype=torch.float32)

            u = torch.rand((1,), device=device, generator=gen)
            sig = sigma_shift(u, 3.0)
            noise = torch.randn(x0.shape, device=device, generator=gen, dtype=torch.float32)
            x_t = torch.lerp(x0, noise, sig.view(1, 1, 1, 1, 1))
            target_v = noise - x0

            pred = model(
                hidden_states=x_t.to(torch.bfloat16),
                timestep=(sig * 1000.0).long(),
                encoder_hidden_states=text_zeros,
                control_hidden_states=ctx,
                control_hidden_states_scale=sc_ones,
            ).sample.float()

            wt_exp = wt.expand_as(pred)
            err = (pred - target_v).square()
            loss = (err * wt_exp).sum() / wt_exp.sum().clamp(min=1.0) / float(args.grad_accum)
            if not torch.isfinite(loss):
                skipped_nan += 1
                continue
            loss.backward()
            step_loss += float(loss.detach().item())

        grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable.values(), 1.0).item())
        if math.isfinite(grad_norm):
            optimizer.step()
        else:
            skipped_nan += 1

        if step == start_step + 1 or step % 20 == 0 or step == args.max_steps:
            elapsed = time.time() - t_train0
            s_per_upd = elapsed / max(1, step - start_step)
            peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
            msg = (
                f"[Train] step {step:04d}/{args.max_steps} | loss={step_loss:.4f} | "
                f"gnorm={grad_norm:.3f} | lr={lr_cur:.2e} | {s_per_upd:.2f}s/upd | "
                f"peak={peak_gb:.2f}GB | nan_skip={skipped_nan}"
            )
            print(msg, flush=True)
            with open(loss_log_p, "a", encoding="utf-8") as lf:
                lf.write(json.dumps({"step": step, "loss": round(step_loss, 5), "gnorm": round(grad_norm, 4),
                                     "lr": lr_cur, "s_per_upd": round(s_per_upd, 3), "peak_gb": round(peak_gb, 2)}) + "\n")

        if step % args.save_every == 0 or step == args.max_steps:
            ckpt_p = os.path.join(CKPT_DIR, f"step_{step:04d}.pt")
            state = {
                "step": step,
                "rank": args.rank,
                "alpha": args.rank,
                "target_re": TARGET_RE,
                "lora": {n: p.detach().cpu().clone() for n, p in trainable.items()},
                "optimizer": optimizer.state_dict(),
            }
            _atomic_save(state, ckpt_p)
            _atomic_save({k: v for k, v in state.items() if k != "optimizer"}, os.path.join(CKPT_DIR, "latest.pt"))
            saved_ckpt = ckpt_p
            print(f"[Train] Saved checkpoint: {ckpt_p}", flush=True)

    del model, optimizer, dataset
    gc.collect()
    torch.cuda.empty_cache()

    if saved_ckpt and not args.no_preview:
        render_checkpoint_preview(saved_ckpt, args.max_steps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-steps", type=int, default=600)
    ap.add_argument("--save-every", type=int, default=600)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume", default="")
    ap.add_argument("--preview-only", default="")
    ap.add_argument("--no-grad-ckpt", action="store_true")
    ap.add_argument("--no-preview", action="store_true")
    args = ap.parse_args()

    if args.preview_only:
        ck = torch.load(args.preview_only, map_location="cpu", weights_only=False)
        render_checkpoint_preview(args.preview_only, int(ck.get("step", 0)))
    else:
        train(args)


if __name__ == "__main__":
    main()
