"""
Single-Scene Photometric 3DGS Refinement PoC using `gsplat >= 1.5` (`scripts/train_gsplat_poc.py`).
Runs inside `tesla-gsplat:cu129` Docker container on NVIDIA RTX PRO 4500 Blackwell (`sm_120`).

Combines:
  - Instant-NuRec metric init + 0.25m explicit Y=0 road completion grid
  - Exact Kerbl/gsplat linear `sh0` (`sh_degree=0` pure Lambertian DC color — zero unseen-angle SH pops)
  - Proper 11x11 Gaussian-kernel masked SSIM (replaces masked moving cars in `rgb` with `gt` so cars never leak!)
  - AbsGS `absgrad` densification (`gsplat.DefaultStrategy(absgrad=True, grow_grad2d=0.0008)`)
  - Anti-needle elongation penalty (`s_max / s_mid > 4.0`) + max-scale cap (`s_max > 0.16m`)
  - Analytical `Y = 0` ground-plane depth supervision on `CS_ROAD` pixels + sky zero-alpha
  - Per-camera learnable exposure affine + gentle shared SE(3) extrinsic residual alignment

Exports before/after evaluation renders at the exact WebGL2 viewer Frame 245 cameras (`h=10.6m`, `h=3.8m`, `az=38°`, `h=32m`)
and held-out per-camera validation PSNR for direct comparison against `NeuralSRender 5B`.
"""

import argparse
import json
import math
import os
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from gsplat.rendering import rasterization
from gsplat.strategy import DefaultStrategy

C0 = 0.28209479177387814


def rodrigues_batch(rvec: torch.Tensor) -> torch.Tensor:
    theta = torch.linalg.norm(rvec, dim=-1, keepdim=True).clamp(min=1e-8)
    k = rvec / theta
    kx, ky, kz = k[..., 0], k[..., 1], k[..., 2]
    z = torch.zeros_like(kx)
    K = torch.stack([
        torch.stack([z, -kz, ky], dim=-1),
        torch.stack([kz, z, -kx], dim=-1),
        torch.stack([-ky, kx, z], dim=-1),
    ], dim=-2)
    eye = torch.eye(3, device=rvec.device, dtype=rvec.dtype).expand_as(K)
    sin_t = torch.sin(theta).unsqueeze(-1)
    cos_t = torch.cos(theta).unsqueeze(-1)
    return eye + sin_t * K + (1.0 - cos_t) * (K @ K)


def make_gauss_window(ws: int, sigma: float, device: torch.device) -> torch.Tensor:
    coords = torch.arange(ws, dtype=torch.float32, device=device) - ws // 2
    g = torch.exp(-(coords ** 2) / (2.0 * sigma * sigma))
    g = g / g.sum()
    return (g[:, None] * g[None, :]).unsqueeze(0).unsqueeze(0).repeat(3, 1, 1, 1)


def gaussian_masked_dssim(rgb: torch.Tensor, gt: torch.Tensor, valid: torch.Tensor, gwin: torch.Tensor) -> torch.Tensor:
    """11x11 Gaussian-weighted DSSIM replacing masked dynamic-car pixels in `rgb` with `gt`."""
    x = (rgb * valid + gt * (1.0 - valid)).permute(2, 0, 1).unsqueeze(0)
    y = gt.permute(2, 0, 1).unsqueeze(0)
    mu_x = F.conv2d(x, gwin, padding=5, groups=3)
    mu_y = F.conv2d(y, gwin, padding=5, groups=3)
    sig_x2 = F.conv2d(x * x, gwin, padding=5, groups=3) - mu_x * mu_x
    sig_y2 = F.conv2d(y * y, gwin, padding=5, groups=3) - mu_y * mu_y
    sig_xy = F.conv2d(x * y, gwin, padding=5, groups=3) - mu_x * mu_y
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    ssim = ((2.0 * mu_x * mu_y + c1) * (2.0 * sig_xy + c2)) / (
        (mu_x * mu_x + mu_y * mu_y + c1) * (sig_x2 + sig_y2 + c2)
    )
    return 1.0 - ssim.mean()


def write_packed_splats_bin(path: str, pos: np.ndarray, scale: np.ndarray, quat_wxyz: np.ndarray, rgb: np.ndarray, opacity: np.ndarray):
    n = pos.shape[0]
    buf = np.zeros((n, 32), dtype=np.uint8)
    buf[:, 0:12] = np.ascontiguousarray(pos.astype(np.float32)).view(np.uint8).reshape(n, 12)
    buf[:, 12:18] = np.ascontiguousarray(np.clip(scale, 0.004, 10.0).astype(np.float16)).view(np.uint8).reshape(n, 6)
    q_xyzw = quat_wxyz[:, [1, 2, 3, 0]]
    q_xyzw /= np.maximum(np.linalg.norm(q_xyzw, axis=1, keepdims=True), 1e-6)
    buf[:, 20:24] = np.clip(np.round(q_xyzw * 127.0), -127, 127).astype(np.int8).view(np.uint8)
    buf[:, 24:28] = np.concatenate([
        np.clip(np.round(rgb * 255.0), 0, 255).astype(np.uint8),
        np.clip(np.round(opacity * 255.0), 0, 255).astype(np.uint8)[:, None],
    ], axis=1)
    with open(path, "wb") as f:
        f.write(buf.tobytes())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="/workspace/output/gsplat_poc_jiaoda/dataset")
    ap.add_argument("--out-dir", default="/workspace/output/gsplat_poc_jiaoda/run_v3")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--max-splats", type=int, default=1600000)
    ap.add_argument("--cams", default="front,back,left_repeater,right_repeater")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t_start = time.time()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda")
    gwin = make_gauss_window(11, 1.5, device)
    print(f"[gsplat-PoC] GPU={torch.cuda.get_device_name(0)} | torch={torch.__version__} | steps={args.steps} | cams={args.cams}", flush=True)

    meta = json.load(open(os.path.join(args.data_dir, "transforms.json"), "r", encoding="utf-8"))
    bg_rgb = torch.tensor(meta["bg_rgb"], device=device, dtype=torch.float32)
    allowed_cams = set(c.strip() for c in args.cams.split(",") if c.strip())

    gz_npz = np.load(os.path.join(args.data_dir, "cam_ground_z.npz"))
    cam_gz_t = {c: torch.from_numpy(gz_npz[f"z_{c}"].astype(np.float32)).to(device) for c in ("front", "back", "left_repeater", "right_repeater")}

    train_views, val_views = [], []
    t_load = time.time()
    for fr in meta["frames"]:
        if fr["cam"] not in allowed_cams:
            continue
        bgr = cv2.imread(os.path.join(args.data_dir, fr["image"]), cv2.IMREAD_COLOR)
        msk = cv2.imread(os.path.join(args.data_dir, fr["mask"]), cv2.IMREAD_COLOR)
        if bgr is None or msk is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        sky_m = (msk[:, :, 0] > 127).astype(np.float32)
        road_m = (msk[:, :, 1] > 127).astype(np.float32)
        valid_m = (msk[:, :, 2] > 127).astype(np.float32)

        c2w = np.array(fr["c2w"], dtype=np.float32)
        w2c = np.linalg.inv(c2w).astype(np.float32)
        K = np.array([[fr["fx"], 0.0, fr["cx"]], [0.0, fr["fy"], fr["cy"]], [0.0, 0.0, 1.0]], dtype=np.float32)
        item = {
            "id": fr["id"],
            "cam": fr["cam"],
            "cam_id": int(fr["cam_id"]),
            "w": int(fr["w"]),
            "h": int(fr["h"]),
            "rgb": torch.from_numpy(rgb),
            "valid": torch.from_numpy(valid_m),
            "road": torch.from_numpy(road_m),
            "sky": torch.from_numpy(sky_m),
            "w2c": torch.from_numpy(w2c),
            "K": torch.from_numpy(K),
        }
        (val_views if fr["split"] == "val" else train_views).append(item)
    print(f"[gsplat-PoC] Loaded train={len(train_views)} val={len(val_views)} views in {time.time()-t_load:.1f}s", flush=True)

    init = np.load(os.path.join(args.data_dir, "init_gaussians.npz"))
    means_np = init["means"].astype(np.float32)
    scales_np = np.clip(init["scales"].astype(np.float32), 0.005, 0.22)
    quats_np = init["quats"].astype(np.float32)
    rgbs_np = np.clip(init["rgbs"].astype(np.float32), 0.01, 0.99)
    opas_np = np.clip(init["opacities"].astype(np.float32), 0.05, 0.95)
    print(f"[gsplat-PoC] Init Gaussians: {len(means_np):,} (inurec={int(init['n_inurec']):,} + road_prior={int(init['n_road_prior']):,})", flush=True)

    means = torch.nn.Parameter(torch.from_numpy(means_np).to(device))
    scales = torch.nn.Parameter(torch.log(torch.from_numpy(scales_np).to(device)))
    quats = torch.nn.Parameter(torch.from_numpy(quats_np).to(device))
    opacities = torch.nn.Parameter(torch.logit(torch.from_numpy(opas_np).to(device)))
    sh0 = torch.nn.Parameter(((torch.from_numpy(rgbs_np) - 0.5) / C0).unsqueeze(1).to(device))

    params = {
        "means": means,
        "scales": scales,
        "quats": quats,
        "opacities": opacities,
        "sh0": sh0,
    }
    scene_scale = 8.0
    lr_means_init = 2.0e-4
    lr_means_final = 1.6e-5
    optimizers = {
        "means": torch.optim.Adam([means], lr=lr_means_init, eps=1e-15),
        "scales": torch.optim.Adam([scales], lr=3.5e-3, eps=1e-15),
        "quats": torch.optim.Adam([quats], lr=1.0e-3, eps=1e-15),
        "opacities": torch.optim.Adam([opacities], lr=3.0e-2, eps=1e-15),
        "sh0": torch.optim.Adam([sh0], lr=2.5e-3, eps=1e-15),
    }

    cam_rvec = torch.nn.Parameter(torch.zeros(4, 3, device=device))
    cam_tvec = torch.nn.Parameter(torch.zeros(4, 3, device=device))
    cam_gain = torch.nn.Parameter(torch.ones(4, 3, device=device))
    cam_bias = torch.nn.Parameter(torch.zeros(4, 3, device=device))
    cam_app_opt = torch.optim.Adam([cam_gain, cam_bias], lr=1.5e-3)
    cam_pose_opt = torch.optim.Adam([
        {"params": [cam_rvec], "lr": 1.2e-4},
        {"params": [cam_tvec], "lr": 2.5e-4},
    ])

    strategy = DefaultStrategy(
        prune_opa=0.015,
        grow_grad2d=0.0008,  # official gsplat threshold for absgrad=True
        grow_scale3d=0.015,
        prune_scale3d=0.08,
        refine_scale2d_stop_iter=0,
        refine_start_iter=600,
        refine_stop_iter=int(args.steps * 0.75),
        reset_every=999999,
        refine_every=200,
        absgrad=True,
        verbose=True,
    )
    strategy.check_sanity(params, optimizers)
    strategy_state = strategy.initialize_state(scene_scale=scene_scale)

    def get_viewmat(w2c_base: torch.Tensor, cid: int) -> torch.Tensor:
        if cid == 0:
            return w2c_base
        rv = cam_rvec[cid].clamp(-0.07, 0.07)  # <= 4.0 deg
        tv = cam_tvec[cid].clamp(-0.20, 0.20)  # <= 20 cm
        R = rodrigues_batch(rv)
        T = torch.eye(4, device=device, dtype=torch.float32)
        T[:3, :3] = R
        T[:3, 3] = tv
        return T @ w2c_base

    def render_view(w2c_t: torch.Tensor, K_t: torch.Tensor, w: int, h: int, bg_t: torch.Tensor, with_depth: bool = True):
        m = params["means"]
        q = F.normalize(params["quats"], dim=-1)
        s = torch.exp(params["scales"]).clamp(max=0.45)
        o = torch.sigmoid(params["opacities"])
        sh = params["sh0"]
        mode = "RGB+ED" if with_depth else "RGB"
        renders, alphas, info = rasterization(
            means=m,
            quats=q,
            scales=s,
            opacities=o,
            colors=sh,
            viewmats=w2c_t.unsqueeze(0),
            Ks=K_t.unsqueeze(0),
            width=w,
            height=h,
            sh_degree=0,
            packed=False,
            absgrad=True,
            render_mode=mode,
            near_plane=0.4,
            far_plane=180.0,
            backgrounds=bg_t.unsqueeze(0) if not with_depth else None,
        )
        rgb_raw = renders[0, :, :, :3]
        alpha = alphas[0, :, :, 0]
        if with_depth:
            rgb = rgb_raw + (1.0 - alpha.unsqueeze(-1)) * bg_t[None, None, :]
            depth = renders[0, :, :, 3]
        else:
            rgb = rgb_raw
            depth = None
        return rgb.clamp(0.0, 1.0), alpha, depth, info

    @torch.no_grad()
    def eval_and_save(tag: str) -> dict:
        psnrs_all = []
        psnrs_by_cam = {c: [] for c in ("front", "back", "left_repeater", "right_repeater")}
        saved_cams = set()
        for v in val_views:
            w2c = get_viewmat(v["w2c"].to(device), v["cam_id"])
            K = v["K"].to(device)
            gt = v["rgb"].to(device)
            valid = v["valid"].to(device).unsqueeze(-1)
            rgb, _, _, _ = render_view(w2c, K, v["w"], v["h"], bg_rgb, with_depth=False)
            if v["cam_id"] != 0:
                g = cam_gain[v["cam_id"]].clamp(0.75, 1.30)
                b = cam_bias[v["cam_id"]].clamp(-0.10, 0.10)
                rgb = (rgb * g + b).clamp(0.0, 1.0)
            mse = (((rgb - gt) ** 2) * valid).sum() / (valid.sum() * 3.0).clamp(min=1.0)
            psnr = float(-10.0 * torch.log10(mse.clamp(min=1e-8)).item())
            psnrs_all.append(psnr)
            psnrs_by_cam[v["cam"]].append(psnr)
            if v["cam"] not in saved_cams:
                pair = np.hstack([
                    (gt.cpu().numpy() * 255).round().astype(np.uint8),
                    (rgb.clamp(0, 1).cpu().numpy() * 255).round().astype(np.uint8),
                ])
                cv2.imwrite(
                    os.path.join(args.out_dir, f"{tag}_val_{v['cam']}_gt_vs_pred.jpg"),
                    cv2.cvtColor(pair, cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, 92],
                )
                saved_cams.add(v["cam"])

        eval_imgs = {}
        hole_pct, lap_var = 0.0, 0.0
        for ec in meta["eval_cameras"]:
            c2w = np.array(ec["c2w"], dtype=np.float32)
            w2c = torch.from_numpy(np.linalg.inv(c2w).astype(np.float32)).to(device)
            K = torch.tensor([[ec["fx"], 0.0, ec["cx"]], [0.0, ec["fy"], ec["cy"]], [0.0, 0.0, 1.0]], device=device, dtype=torch.float32)
            rgb, alpha, _, _ = render_view(w2c, K, ec["w"], ec["h"], bg_rgb, with_depth=False)
            im_u8 = (rgb.clamp(0.0, 1.0).cpu().numpy() * 255.0).round().astype(np.uint8)
            out_p = os.path.join(args.out_dir, f"{tag}_{ec['name']}.png")
            cv2.imwrite(out_p, cv2.cvtColor(im_u8, cv2.COLOR_RGB2BGR))
            eval_imgs[ec["name"]] = out_p
            if ec["name"] == "fsd15_default_h10_6":
                hole_pct = float((alpha < 0.5).float().mean().item() * 100.0)
                gray = cv2.cvtColor(im_u8, cv2.COLOR_RGB2GRAY)
                lap_var = float(cv2.Laplacian(gray, cv2.CV_32F).var())

        per_cam = {c: round(float(np.mean(vs)), 2) for c, vs in psnrs_by_cam.items() if vs}
        res = {
            "tag": tag,
            "n_splats": int(params["means"].shape[0]),
            "val_psnr_all": round(float(np.mean(psnrs_all)), 2) if psnrs_all else 0.0,
            "val_psnr_front": per_cam.get("front", 0.0),
            "val_psnr_by_cam": per_cam,
            "h10_6_hole_pct": round(hole_pct, 2),
            "h10_6_laplacian": round(lap_var, 1),
            "eval_imgs": eval_imgs,
        }
        print(
            f"[EVAL {tag}] N={res['n_splats']:,} | PSNR(all)={res['val_psnr_all']:.2f} dB {per_cam} | "
            f"h10.6m holes={res['h10_6_hole_pct']:.2f}% | sharp={res['h10_6_laplacian']:.1f}",
            flush=True,
        )
        return res

    eval_logs = [eval_and_save("step0000_init")]

    n_train = len(train_views)
    perm = np.random.permutation(n_train)
    cursor = 0
    t_tr0 = time.time()
    torch.cuda.reset_peak_memory_stats()

    for step in range(1, args.steps + 1):
        frac = step / float(args.steps)
        lr_m = lr_means_init * ((lr_means_final / lr_means_init) ** frac)
        for pg in optimizers["means"].param_groups:
            pg["lr"] = lr_m

        if cursor >= n_train:
            perm = np.random.permutation(n_train)
            cursor = 0
        v = train_views[int(perm[cursor])]
        cursor += 1

        gt = v["rgb"].to(device, non_blocking=True)
        valid = v["valid"].to(device, non_blocking=True).unsqueeze(-1)
        road_m = v["road"].to(device, non_blocking=True)
        sky_m = v["sky"].to(device, non_blocking=True)
        w2c = get_viewmat(v["w2c"].to(device), v["cam_id"])
        K = v["K"].to(device)

        rgb, alpha, depth, info = render_view(w2c, K, v["w"], v["h"], bg_rgb, with_depth=True)

        if v["cam_id"] != 0:
            g = cam_gain[v["cam_id"]].clamp(0.75, 1.30)
            b = cam_bias[v["cam_id"]].clamp(-0.10, 0.10)
            rgb_app = (rgb * g + b).clamp(0.0, 1.0)
        else:
            rgb_app = rgb

        # 1. Masked L1 + Proper 11x11 Gaussian SSIM (zero moving-car bleed!)
        l1 = (torch.abs(rgb_app - gt) * valid).sum() / (valid.sum() * 3.0).clamp(min=1.0)
        dssim = gaussian_masked_dssim(rgb_app, gt, valid, gwin)
        loss_photo = 0.80 * l1 + 0.20 * dssim

        # 2. Analytical Y=0 Road Depth Supervision
        gz = cam_gz_t[v["cam"]]
        if road_m.sum() > 100:
            rd_ok = (road_m > 0.5) & (alpha > 0.35) & (gz > 1.8) & (gz < 30.0)
            loss_road = F.smooth_l1_loss(depth[rd_ok], gz[rd_ok], beta=0.35) if rd_ok.any() else torch.tensor(0.0, device=device)
        else:
            loss_road = torch.tensor(0.0, device=device)

        # 3. Sky Zero-Alpha Supervision
        loss_sky = (alpha * sky_m).sum() / sky_m.sum().clamp(min=1.0) if sky_m.sum() > 100 else torch.tensor(0.0, device=device)

        # 4. Anti-Needle Elongation Regularization (protects flat pancakes!) + max-scale cap
        s_exp = torch.exp(params["scales"])
        s_sort, _ = torch.sort(s_exp, dim=-1)
        needle_ratio = s_sort[:, 2] / s_sort[:, 1].clamp(min=1e-4)
        loss_needle = F.relu(needle_ratio - 4.0).mean() + 2.0 * F.relu(s_sort[:, 2] - 0.16).mean()

        # 5. Gentle camera regularizer
        loss_cam = 0.05 * ((cam_gain[1:] - 1.0) ** 2).mean() + 0.10 * (cam_bias[1:] ** 2).mean() + 0.5 * (cam_rvec[1:] ** 2).mean() + 0.5 * (cam_tvec[1:] ** 2).mean()

        loss = loss_photo + 0.04 * loss_road + 0.08 * loss_sky + 0.015 * loss_needle + loss_cam

        strategy.step_pre_backward(params, optimizers, strategy_state, step, info)
        loss.backward()

        for opt in optimizers.values():
            opt.step()
            opt.zero_grad(set_to_none=True)
        if step >= 200:
            cam_app_opt.step()
        if step >= 800:
            cam_pose_opt.step()
        cam_app_opt.zero_grad(set_to_none=True)
        cam_pose_opt.zero_grad(set_to_none=True)

        if params["means"].shape[0] < args.max_splats:
            strategy.step_post_backward(params, optimizers, strategy_state, step, info, packed=False)

        if step % 500 == 0:
            dt_s = time.time() - t_tr0
            print(
                f"  step {step:4d}/{args.steps} ({dt_s:5.1f}s) | N={params['means'].shape[0]:7,} | "
                f"L={loss.item():.4f} (photo={loss_photo.item():.4f} road={loss_road.item():.4f} sky={loss_sky.item():.4f} ndl={loss_needle.item():.4f})",
                flush=True,
            )

        if step in (2000, 4000, args.steps):
            eval_logs.append(eval_and_save(f"step{step:04d}"))

    peak_gb = torch.cuda.max_memory_allocated() / 1e9
    with torch.no_grad():
        m_f = params["means"].cpu().numpy()
        s_f = torch.exp(params["scales"]).clamp(0.004, 0.45).cpu().numpy()
        q_f = F.normalize(params["quats"], dim=-1).cpu().numpy()
        c_f = np.clip(params["sh0"][:, 0, :].cpu().numpy() * C0 + 0.5, 0.0, 1.0)
        o_f = torch.sigmoid(params["opacities"]).cpu().numpy()
        keep = o_f >= 0.03
        bin_p = os.path.join(args.out_dir, "gsplat_refined.bin")
        write_packed_splats_bin(bin_p, m_f[keep], s_f[keep], q_f[keep], c_f[keep], o_f[keep])

    summary = {
        "steps": args.steps,
        "cams": args.cams,
        "train_sec": round(time.time() - t_tr0, 1),
        "total_sec": round(time.time() - t_start, 1),
        "peak_vram_gb": round(peak_gb, 2),
        "final_splats_kept": int(keep.sum()),
        "cam_rvec_deg": (cam_rvec.detach().cpu().numpy() * 57.2958).round(3).tolist(),
        "cam_tvec_m": cam_tvec.detach().cpu().numpy().round(4).tolist(),
        "cam_gain": cam_gain.detach().cpu().numpy().round(3).tolist(),
        "cam_bias": cam_bias.detach().cpu().numpy().round(3).tolist(),
        "evals": eval_logs,
    }
    with open(os.path.join(args.out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[GSPLAT_POC_DONE] train={summary['train_sec']}s | peak_vram={summary['peak_vram_gb']} GB | kept={summary['final_splats_kept']:,}", flush=True)


if __name__ == "__main__":
    main()
