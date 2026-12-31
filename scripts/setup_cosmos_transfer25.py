"""
High-Speed ModelScope Downloader + Official Diffusers Converter for
`nvidia/Cosmos-Transfer2.5-2B` on Windows (`scripts/setup_cosmos_transfer25.py`).

Uses Alibaba's domestic ModelScope CDN (7-40 MB/s vs 0.36 MB/s on HF US CDN):
  1. Reuses local `models/Wan2.1-VACE-1.3B-diffusers/vae` (507,591,892 bytes, exact match!).
  2. Downloads `Cosmos-Reason1-7B` text encoder shards (16.58 GB) + `tokenizer.json`
     from `nv-community/Cosmos-Reason1-7B` into `models/Cosmos-Transfer2.5-2B/general/`.
  3. Stages each official latest Cosmos-Transfer2.5-2B checkpoint one-by-one from
     `nv-community/Cosmos-Transfer2.5-2B`:
       - depth (`626e6618-bfcd-4d9a-a077-1409e2ce353f_ema_bf16.pt`, 5.53 GB) -> general/transformer + controlnet_depth
       - edge  (`61f5694b-0ad5-4ecd-8ad7-c8545627d125_ema_bf16.pt`, 5.53 GB) -> controlnet_edge
       - blur  (`ba2f44f2-c726-4fe7-949f-597069d9b91c_ema_bf16.pt`, 5.53 GB) -> controlnet_blur
     Converts via official `third_party/convert_cosmos_to_diffusers.py` (`strict=True`),
     and immediately deletes each staged `.pt` to keep `E:\\` disk space spacious.
  4. Runs a quick offline load verification of all converted components.
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
import gc
import json
import os
from pathlib import Path
import shutil
import sys
import threading
import time

import requests
from requests.adapters import HTTPAdapter
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models" / "Cosmos-Transfer2.5-2B"
GENERAL_DIR = MODELS_DIR / "general"
STAGE_DIR = MODELS_DIR / "_stage"
THIRD_PARTY_DIR = ROOT_DIR / "third_party"

MS_REASON_REPO = "nv-community/Cosmos-Reason1-7B"
MS_TRANSFER_REPO = "nv-community/Cosmos-Transfer2.5-2B"
TRANSFORMER_TYPE = "Cosmos-2.5-Transfer-General-2B"

TEXT_ENCODER_SHARDS = [
    "model-00001-of-00004.safetensors",
    "model-00002-of-00004.safetensors",
    "model-00003-of-00004.safetensors",
    "model-00004-of-00004.safetensors",
]

TRANSFER_CKPTS = [
    ("depth", "general/depth/626e6618-bfcd-4d9a-a077-1409e2ce353f_ema_bf16.pt", True),
    ("edge", "general/edge/61f5694b-0ad5-4ecd-8ad7-c8545627d125_ema_bf16.pt", False),
    ("blur", "general/blur/ba2f44f2-c726-4fe7-949f-597069d9b91c_ema_bf16.pt", False),
]


def download_ms_resumable(repo_id: str, remote_path: str, dst_path: Path, num_workers: int = 8) -> Path:
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://modelscope.cn/models/{repo_id}/resolve/master/{remote_path}"

    sess = requests.Session()
    adapter = HTTPAdapter(pool_connections=num_workers + 4, pool_maxsize=num_workers + 4, max_retries=4)
    sess.mount("https://", adapter)
    sess.mount("http://", adapter)
    sess.headers.update({"User-Agent": "Mozilla/5.0"})

    # Probe real file size & range support
    r0 = sess.get(url, headers={"Range": "bytes=0-15"}, stream=True, timeout=25)
    if r0.status_code not in (200, 206):
        raise RuntimeError(f"ModelScope probe failed ({r0.status_code}) for {url}")
    final_url = r0.url
    cr = r0.headers.get("Content-Range", "")
    accept_ranges = (r0.status_code == 206) and ("/" in cr)
    total_size = int(cr.split("/")[-1]) if accept_ranges else int(r0.headers.get("Content-Length", "0"))
    r0.close()

    if dst_path.exists() and total_size > 0 and dst_path.stat().st_size == total_size:
        print(f"[SKIP cached] {dst_path.name} ({total_size/1e9:.2f} GB)", flush=True)
        return dst_path

    if not accept_ranges or total_size < 16 * 1024 * 1024:
        t0 = time.time()
        print(f"[MS] Downloading {repo_id}/{remote_path} ({total_size/1e6:.1f} MB)...", flush=True)
        tmp_path = dst_path.with_suffix(dst_path.suffix + ".tmp")
        with sess.get(url, stream=True, timeout=60) as r:
            r.raise_for_status()
            with open(tmp_path, "wb") as f:
                for ch in r.iter_content(chunk_size=1024 * 1024):
                    if ch:
                        f.write(ch)
        tmp_path.replace(dst_path)
        dt = max(0.05, time.time() - t0)
        print(f"[OK] {dst_path.name} ({dst_path.stat().st_size/1e6:.1f} MB in {dt:.1f}s)", flush=True)
        return dst_path

    chunk_sz = 8 * 1024 * 1024
    n_chunks = (total_size + chunk_sz - 1) // chunk_sz
    part_path = Path(str(dst_path) + ".part")
    meta_path = Path(str(dst_path) + ".done8m.json")

    done_chunks = set()
    if part_path.exists() and part_path.stat().st_size == total_size and meta_path.exists():
        try:
            done_chunks = set(json.loads(meta_path.read_text(encoding="utf-8")))
        except Exception:
            done_chunks = set()
    else:
        with open(part_path, "wb") as f:
            f.truncate(total_size)

    pending = [i for i in range(n_chunks) if i not in done_chunks]
    print(
        f"[MS-Parallel x{num_workers}] {repo_id}/{remote_path} ({total_size/1e9:.2f} GB, "
        f"{len(done_chunks)}/{n_chunks} chunks done)",
        flush=True,
    )

    lock = threading.Lock()
    bytes_new = 0
    t_start = time.time()
    last_log = [t_start]
    fd = os.open(str(part_path), os.O_RDWR | getattr(os, "O_BINARY", 0))

    def fetch_one(ci: int) -> int:
        start = ci * chunk_sz
        end = min(total_size - 1, start + chunk_sz - 1)
        expected = end - start + 1
        for attempt in range(5):
            try:
                use_url = final_url if attempt < 2 else url
                with sess.get(use_url, headers={"Range": f"bytes={start}-{end}"}, timeout=45) as r:
                    if r.status_code != 206:
                        raise IOError(f"HTTP {r.status_code}")
                    data = r.content
                if len(data) != expected:
                    raise IOError(f"Short read {len(data)} != {expected}")
                with lock:
                    os.lseek(fd, start, os.SEEK_SET)
                    os.write(fd, data)
                return ci
            except Exception as e:
                if attempt == 4:
                    raise RuntimeError(f"Chunk {ci} failed after 5 tries: {e}") from e
                time.sleep(1.5 * (attempt + 1))
        return ci

    try:
        with ThreadPoolExecutor(max_workers=num_workers) as ex:
            futs = [ex.submit(fetch_one, ci) for ci in pending]
            for fut in as_completed(futs):
                ci = fut.result()
                start = ci * chunk_sz
                end = min(total_size - 1, start + chunk_sz - 1)
                with lock:
                    done_chunks.add(ci)
                    bytes_new += (end - start + 1)
                    if len(done_chunks) % 8 == 0 or len(done_chunks) == n_chunks:
                        meta_path.write_text(json.dumps(sorted(done_chunks)), encoding="utf-8")
                    now = time.time()
                    if now - last_log[0] >= 5.0 or len(done_chunks) == n_chunks:
                        pct = 100.0 * len(done_chunks) / n_chunks
                        spd = (bytes_new / 1e6) / max(0.1, now - t_start)
                        eta = ((total_size - len(done_chunks) * chunk_sz) / 1e6) / max(0.1, spd) if len(done_chunks) < n_chunks else 0.0
                        print(f"  {dst_path.name}: {pct:5.1f}% ({len(done_chunks)}/{n_chunks}) | {spd:5.1f} MB/s | ETA {eta:5.0f}s", flush=True)
                        last_log[0] = now
    finally:
        os.close(fd)

    part_path.replace(dst_path)
    if meta_path.exists():
        meta_path.unlink()
    dt = max(0.1, time.time() - t_start)
    print(f"[OK] {dst_path.name} ({total_size/1e9:.2f} GB) in {dt:.1f}s", flush=True)
    return dst_path


def ensure_local_vae():
    dst_vae = GENERAL_DIR / "vae"
    dst_st = dst_vae / "diffusion_pytorch_model.safetensors"
    dst_cfg = dst_vae / "config.json"
    src_vae = ROOT_DIR / "models" / "Wan2.1-VACE-1.3B-diffusers" / "vae"
    if not dst_st.exists() or dst_st.stat().st_size != 507591892:
        dst_vae.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_vae / "diffusion_pytorch_model.safetensors", dst_st)
        shutil.copy2(src_vae / "config.json", dst_cfg)
    print(f"[OK] Reused local Wan2.1 VAE ({dst_st.stat().st_size/1e6:.1f} MB)", flush=True)


def convert_single_transfer_ckpt(name: str, ckpt_path: Path, save_transformer: bool):
    sys.path.insert(0, str(THIRD_PARTY_DIR))
    import convert_cosmos_to_diffusers as cc

    tf_out = GENERAL_DIR / "transformer"
    cn_out = MODELS_DIR / f"controlnet_{name}"

    t0 = time.time()
    print(f"\n[Convert] Loading {ckpt_path.name} on CPU ({ckpt_path.stat().st_size/1e9:.2f} GB)...", flush=True)
    raw = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    raw_sd = cc.get_state_dict(raw)
    del raw

    base_sd = {}
    ctrl_sd = {}
    for k, v in raw_sd.items():
        plain_key = k.removeprefix("net.") if k.startswith("net.") else k
        if "control" in plain_key.lower():
            ctrl_sd[k] = v
        else:
            base_sd[k] = v
    del raw_sd
    assert len(base_sd.keys() & ctrl_sd.keys()) == 0
    print(f"  Split keys: base={len(base_sd)} control={len(ctrl_sd)}", flush=True)

    transformer = cc.convert_transformer(TRANSFORMER_TYPE, state_dict=base_sd, weights_only=False)
    transformer = transformer.to(dtype=torch.bfloat16)
    converted_base_sd = transformer.state_dict()
    if save_transformer:
        tf_out.mkdir(parents=True, exist_ok=True)
        transformer.save_pretrained(tf_out, safe_serialization=True, max_shard_size="5GB")
        print(f"  [Saved] {tf_out}", flush=True)
    del transformer, base_sd
    gc.collect()

    controlnet = cc.convert_controlnet(TRANSFORMER_TYPE, ctrl_sd, converted_base_sd, weights_only=False)
    controlnet = controlnet.to(dtype=torch.bfloat16)
    cn_out.mkdir(parents=True, exist_ok=True)
    controlnet.save_pretrained(cn_out, safe_serialization=True, max_shard_size="5GB")
    print(f"  [Saved] {cn_out} (converted in {time.time() - t0:.1f}s)", flush=True)
    del controlnet, ctrl_sd, converted_base_sd
    gc.collect()


def verify_all_loaded():
    from diffusers import AutoencoderKLWan, CosmosControlNetModel, CosmosTransformer3DModel, UniPCMultistepScheduler
    from transformers import AutoTokenizer

    print("\n[Verify] Checking offline diffusers loading...", flush=True)
    tok = AutoTokenizer.from_pretrained(str(GENERAL_DIR / "tokenizer"), local_files_only=True)
    sch = UniPCMultistepScheduler.from_pretrained(str(GENERAL_DIR / "scheduler"), local_files_only=True)
    vae = AutoencoderKLWan.from_pretrained(str(GENERAL_DIR / "vae"), torch_dtype=torch.bfloat16, local_files_only=True)
    tf = CosmosTransformer3DModel.from_pretrained(str(GENERAL_DIR / "transformer"), torch_dtype=torch.bfloat16, local_files_only=True)
    cns = [
        CosmosControlNetModel.from_pretrained(str(MODELS_DIR / f"controlnet_{n}"), torch_dtype=torch.bfloat16, local_files_only=True)
        for n in ("depth", "edge", "blur")
    ]
    print(
        f"[VERIFY_OK] tok={tok.__class__.__name__} sch={sch.__class__.__name__} "
        f"vae={vae.__class__.__name__} tf={tf.__class__.__name__} cns={len(cns)}",
        flush=True,
    )
    del tok, sch, vae, tf, cns
    gc.collect()


def main():
    t_all = time.time()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    STAGE_DIR.mkdir(parents=True, exist_ok=True)

    ensure_local_vae()

    # 1. Text encoder + tokenizer from nv-community/Cosmos-Reason1-7B (16.58 GB)
    te_dir = GENERAL_DIR / "text_encoder"
    tok_dir = GENERAL_DIR / "tokenizer"
    for fn in ("config.json", "generation_config.json", "model.safetensors.index.json"):
        if not (te_dir / fn).exists():
            download_ms_resumable(MS_REASON_REPO, fn, te_dir / fn, num_workers=1)
    for fn in TEXT_ENCODER_SHARDS:
        download_ms_resumable(MS_REASON_REPO, fn, te_dir / fn, num_workers=8)
    if not (tok_dir / "tokenizer.json").exists():
        download_ms_resumable(MS_REASON_REPO, "tokenizer.json", tok_dir / "tokenizer.json", num_workers=1)

    # 2. Stage, convert (strict=True), and immediately delete raw .pt checkpoints one-by-one
    for name, remote_path, save_tf in TRANSFER_CKPTS:
        tf_done = (GENERAL_DIR / "transformer" / "diffusion_pytorch_model.safetensors").exists()
        cn_done = (MODELS_DIR / f"controlnet_{name}" / "diffusion_pytorch_model.safetensors").exists()
        if cn_done and (not save_tf or tf_done):
            print(f"[SKIP] controlnet_{name} (and transformer={tf_done}) already converted!", flush=True)
            continue

        pt_path = STAGE_DIR / f"{name}.pt"
        download_ms_resumable(MS_TRANSFER_REPO, remote_path, pt_path, num_workers=8)
        convert_single_transfer_ckpt(name, pt_path, save_transformer=(save_tf and not tf_done))
        pt_path.unlink(missing_ok=True)
        print(f"[Cleanup] Deleted staged {pt_path.name}", flush=True)

    if STAGE_DIR.exists():
        shutil.rmtree(STAGE_DIR, ignore_errors=True)

    verify_all_loaded()

    total_gb = sum(p.stat().st_size for p in MODELS_DIR.rglob("*") if p.is_file()) / 1e9
    e_free = shutil.disk_usage("E:\\").free / 1e9
    c_free = shutil.disk_usage("C:\\").free / 1e9
    print(f"\n[DONE] Cosmos-Transfer2.5-2B ready ({total_gb:.2f} GB) in {time.time() - t_all:.1f}s", flush=True)
    print(f"[DISK] E:\\ free = {e_free:.1f} GB | C:\\ free = {c_free:.1f} GB", flush=True)


if __name__ == "__main__":
    main()
