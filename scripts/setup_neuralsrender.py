r"""
High-Speed Resumable `hf-mirror.com` + `ModelScope` Hybrid Checkpoint Downloader for NeuralSRender
(`Wan2.2-TI2V-5B` + `stardustlu/NeuralSRender` Official Driving G-Buffer LoRAs):

  1. Uses `https://hf-mirror.com` (`HF_ENDPOINT=https://hf-mirror.com`, `HF_HUB_DISABLE_XET=1`) for
     HuggingFace-hosted `stardustlu/NeuralSRender` (`synthetic_city_lora.safetensors` + `real_dv_lora.safetensors`).
  2. Accelerates `Wan-AI/Wan2.2-TI2V-5B` (`Wan2.2_VAE.pth` 2.82 GB + 3 DiT shards) via Alibaba's domestic
     `ModelScope` mirror (60+ MB/s CDN, with automatic fallback to `https://hf-mirror.com`), staging each FP32 DiT
     shard one-by-one in `%TEMP%` and immediately converting to `BF16` (`*-bf16.safetensors`, 10.0 GB total instead
     of 20.0 GB) so `E:\` keeps ~19+ GB free.
  3. Reuses local `models/Wan2.1-VACE-1.3B-diffusers/text_encoder` + `tokenizer` (`UMT5-XXL`, saving 11.4 GB).
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
import gc
import json
import os
import shutil
import subprocess
import tempfile
import threading
import time

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"

from huggingface_hub import hf_hub_download
from modelscope import model_file_download
import requests
from requests.adapters import HTTPAdapter
from safetensors import safe_open
from safetensors.torch import save_file
import torch

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXT_DIR = os.path.join(ROOT_DIR, "external_repos")
NSR_REPO_DIR = os.path.join(EXT_DIR, "NeuralSRender")
NSR_MODELS_DIR = os.path.join(ROOT_DIR, "models", "NeuralSRender")
WAN22_DIR = os.path.join(ROOT_DIR, "models", "Wan2.2-TI2V-5B")
STAGE_TMP = os.path.join(tempfile.gettempdir(), "_nsrender_hfmirror_stage")


def clone_neuralsrender_repo():
    os.makedirs(EXT_DIR, exist_ok=True)
    check_py = os.path.join(NSR_REPO_DIR, "diffsynth", "pipelines", "wan_video_contlora_infer.py")
    if os.path.exists(check_py):
        print(f"[SKIP] NeuralSRender repo already present at {NSR_REPO_DIR}", flush=True)
        return
    if os.path.exists(NSR_REPO_DIR):
        shutil.rmtree(NSR_REPO_DIR, ignore_errors=True)
    url = "https://github.com/WHU-USI3DV/NeuralSRender.git"
    print(f"[GIT] Cloning NeuralSRender from {url} ...", flush=True)
    rc = subprocess.call(["git", "clone", "--depth", "1", url, NSR_REPO_DIR])
    if rc != 0 or not os.path.exists(check_py):
        raise RuntimeError("Failed to clone WHU-USI3DV/NeuralSRender.")


def download_via_hfmirror_resumable(repo_id: str, filename: str, dst_path: str, min_bytes: int = 100):
    os.makedirs(os.path.dirname(dst_path), exist_ok=True)
    if os.path.exists(dst_path) and os.path.getsize(dst_path) >= min_bytes:
        print(f"[SKIP cached] {dst_path} ({os.path.getsize(dst_path)/1e6:.1f} MB)", flush=True)
        return dst_path

    # Clean stale pre-allocated .part from earlier script if no .done4m.json exists
    old_part = dst_path + ".part"
    meta_path = dst_path + ".done4m.json"
    if os.path.exists(old_part) and not os.path.exists(meta_path):
        try:
            os.remove(old_part)
        except Exception:
            pass

    # Path A: Use moderate 6-worker 4MB checkpointed Range streaming directly from hf-mirror.com (prints live MB/s every 5 chunks!)
    sess = requests.Session()
    num_workers = 6
    adapter = HTTPAdapter(pool_connections=num_workers + 4, pool_maxsize=num_workers + 4, max_retries=3)
    sess.mount("https://", adapter)
    sess.mount("http://", adapter)
    sess.headers.update({"User-Agent": "Mozilla/5.0"})

    mirror_url = f"https://hf-mirror.com/{repo_id}/resolve/main/{filename}"
    try:
        r0 = sess.get(mirror_url, headers={"Range": "bytes=0-15"}, stream=True, timeout=20)
        final_url = r0.url
        cr = r0.headers.get("Content-Range", "")
        accept_ranges = (r0.status_code == 206) and ("/" in cr)
        total_size = int(cr.split("/")[-1]) if accept_ranges else int(r0.headers.get("Content-Length", "0"))
        r0.close()
    except Exception as e:
        print(f"  [Probe fallback to hf_hub_download] {e}", flush=True)
        accept_ranges = False
        total_size = 0

    if not accept_ranges or total_size < 8 * 1024 * 1024:
        t0 = time.time()
        print(f"[HF-MIRROR] Downloading {repo_id}/{filename} via hf_hub_download ...", flush=True)
        dl_dir = os.path.dirname(dst_path)
        p = hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            local_dir=dl_dir,
            endpoint="https://hf-mirror.com",
        )
        if os.path.abspath(p) != os.path.abspath(dst_path):
            shutil.move(p, dst_path)
        dt = max(0.1, time.time() - t0)
        sz = os.path.getsize(dst_path) / 1e6
        print(f"[DONE] {dst_path} ({sz:.1f} MB in {dt:.1f}s, {sz/dt:.1f} MB/s)", flush=True)
        return dst_path

    # Checkpointed 4MB Range streaming via hf-mirror.com resolved CDN URL
    chunk_sz = 4 * 1024 * 1024
    part_path = dst_path + ".part"
    done_chunks = set()
    if os.path.exists(part_path) and os.path.getsize(part_path) == total_size and os.path.exists(meta_path):
        try:
            done_chunks = set(json.load(open(meta_path, "r", encoding="utf-8")))
        except Exception:
            done_chunks = set()
    else:
        with open(part_path, "wb") as f:
            f.truncate(total_size)

    n_chunks = (total_size + chunk_sz - 1) // chunk_sz
    todo = []
    for cid in range(n_chunks):
        if cid not in done_chunks:
            s = cid * chunk_sz
            e = min(total_size - 1, s + chunk_sz - 1)
            todo.append((cid, s, e))

    if not todo:
        os.replace(part_path, dst_path)
        if os.path.exists(meta_path):
            os.remove(meta_path)
        return dst_path

    cdn_ref = [final_url]
    url_lock = threading.Lock()
    file_lock = threading.Lock()
    t0 = time.time()
    bytes_dl = [0]
    print(f"[HF-MIRROR x{num_workers}] {repo_id}/{filename} ({total_size/1e6:.1f} MB) -> {len(todo)}/{n_chunks} chunks...", flush=True)

    def _refresh_url():
        r = sess.get(mirror_url, headers={"Range": "bytes=0-15"}, stream=True, timeout=20)
        u = r.url
        r.close()
        return u

    def _worker(item):
        cid, s, e = item
        want = e - s + 1
        for att in range(8):
            try:
                u = cdn_ref[0]
                with sess.get(u, headers={"Range": f"bytes={s}-{e}"}, stream=True, timeout=(12, 45)) as r:
                    if r.status_code in (401, 403, 429, 502, 503, 504):
                        time.sleep(1.0 * (att + 1))
                        with url_lock:
                            cdn_ref[0] = _refresh_url()
                        continue
                    if r.status_code != 206:
                        raise IOError(f"Expected HTTP 206 Partial Content, got {r.status_code}")
                    pieces = []
                    got = 0
                    for blk in r.iter_content(chunk_size=262144):
                        if blk:
                            pieces.append(blk)
                            got += len(blk)
                            if got > want:
                                raise IOError(f"Over-read {got}>{want}")
                if got != want:
                    raise IOError(f"Short read {got}/{want}")
                buf = b"".join(pieces)
                with file_lock:
                    with open(part_path, "r+b") as fp:
                        fp.seek(s)
                        fp.write(buf)
                    done_chunks.add(cid)
                    bytes_dl[0] += want
                return
            except Exception as err:
                last_err = err
                time.sleep(0.8 * (att + 1))
                if att in (2, 5):
                    try:
                        with url_lock:
                            cdn_ref[0] = _refresh_url()
                    except Exception:
                        pass
        raise RuntimeError(f"Chunk {cid} failed on {filename}: {last_err}")

    try:
        completed = 0
        with ThreadPoolExecutor(max_workers=num_workers) as pool:
            futs = [pool.submit(_worker, it) for it in todo]
            for fut in as_completed(futs):
                fut.result()
                completed += 1
                if completed % 10 == 0 or completed == len(todo):
                    with file_lock:
                        with open(meta_path, "w", encoding="utf-8") as mf:
                            json.dump(sorted(done_chunks), mf)
                    dt = max(0.1, time.time() - t0)
                    spd = (bytes_dl[0] / 1e6) / dt
                    pct = 100.0 * len(done_chunks) / n_chunks
                    rem_mb = (n_chunks - len(done_chunks)) * (chunk_sz / 1e6)
                    print(f"  [{filename}] {len(done_chunks)}/{n_chunks} ({pct:.1f}%) | {spd:.2f} MB/s | ETA {rem_mb/max(spd,0.1):.0f}s", flush=True)

        os.replace(part_path, dst_path)
        if os.path.exists(meta_path):
            os.remove(meta_path)
        dt = max(0.1, time.time() - t0)
        print(f"[DONE] {dst_path} ({total_size/1e6:.1f} MB in {dt:.1f}s)", flush=True)
        return dst_path
    except Exception as range_err:
        print(f"  [WARN] Range pool interrupted ({range_err}); falling back to hf_hub_download via hf-mirror.com ...", flush=True)
        p = hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            local_dir=os.path.dirname(dst_path),
            endpoint="https://hf-mirror.com",
        )
        if os.path.abspath(p) != os.path.abspath(dst_path):
            shutil.move(p, dst_path)
        return dst_path


def convert_safetensors_to_bf16(src_path: str, dst_path: str):
    t0 = time.time()
    tensors = {}
    with safe_open(src_path, framework="pt", device="cpu") as f:
        for k in f.keys():
            t = f.get_tensor(k)
            if t.is_floating_point() and t.dtype != torch.bfloat16:
                t = t.to(torch.bfloat16)
            tensors[k] = t
    os.makedirs(os.path.dirname(dst_path), exist_ok=True)
    tmp_dst = dst_path + ".tmp"
    save_file(tensors, tmp_dst)
    os.replace(tmp_dst, dst_path)
    tensors.clear()
    gc.collect()
    print(f"  [BF16-CONVERT] Saved {dst_path} ({os.path.getsize(dst_path)/1e6:.1f} MB in {time.time()-t0:.1f}s)", flush=True)


def download_via_modelscope_or_hfmirror(repo_id: str, filename: str, dst_path: str, min_bytes: int = 100):
    os.makedirs(os.path.dirname(dst_path), exist_ok=True)
    if os.path.exists(dst_path) and os.path.getsize(dst_path) >= min_bytes:
        print(f"[SKIP cached] {dst_path} ({os.path.getsize(dst_path)/1e6:.1f} MB)", flush=True)
        return dst_path

    # Clean up any leftover pre-allocated .part / .done4m.json from throttled hf-mirror stream
    for ext in (".part", ".done4m.json"):
        stale = dst_path + ext
        if os.path.exists(stale):
            try:
                os.remove(stale)
            except Exception:
                pass

    ms_stage = os.path.join(STAGE_TMP, "_ms_dl")
    try:
        shutil.rmtree(ms_stage, ignore_errors=True)
        os.makedirs(ms_stage, exist_ok=True)
        t0 = time.time()
        print(f"[MODELSCOPE 60MB/s] Pulling {repo_id} :: {filename} -> {dst_path} ...", flush=True)
        p = model_file_download(model_id=repo_id, file_path=filename, local_dir=ms_stage)
        if os.path.abspath(p) != os.path.abspath(dst_path):
            shutil.move(p, dst_path)
        shutil.rmtree(ms_stage, ignore_errors=True)
        dt = max(0.1, time.time() - t0)
        sz_mb = os.path.getsize(dst_path) / 1e6
        print(f"[DONE] {dst_path} ({sz_mb:.1f} MB in {dt:.1f}s, {sz_mb/dt:.1f} MB/s)", flush=True)
        return dst_path
    except Exception as ms_err:
        print(f"  [WARN] ModelScope failed ({ms_err}); falling back to hf-mirror.com ...", flush=True)
        shutil.rmtree(ms_stage, ignore_errors=True)
        return download_via_hfmirror_resumable(repo_id, filename, dst_path, min_bytes=min_bytes)


def main():
    t_all = time.time()
    os.environ["MODELSCOPE_CACHE"] = os.path.join(STAGE_TMP, "_ms_cache")
    clone_neuralsrender_repo()

    # 1. Official NeuralSRender G-Buffer LoRAs from hf-mirror.com
    download_via_hfmirror_resumable(
        "stardustlu/NeuralSRender",
        "synthetic_city_lora.safetensors",
        os.path.join(NSR_MODELS_DIR, "synthetic_city_lora.safetensors"),
        min_bytes=160_000_000,
    )
    download_via_hfmirror_resumable(
        "stardustlu/NeuralSRender",
        "real_dv_lora.safetensors",
        os.path.join(NSR_MODELS_DIR, "real_dv_lora.safetensors"),
        min_bytes=155_000_000,
    )

    # 2. Wan2.2-TI2V-5B Configs (from hf-mirror.com) + Wan2.2_VAE.pth (ModelScope high-speed mirror + hf-mirror fallback)
    os.makedirs(WAN22_DIR, exist_ok=True)
    for cfg in ("config.json", "configuration.json"):
        download_via_hfmirror_resumable("Wan-AI/Wan2.2-TI2V-5B", cfg, os.path.join(WAN22_DIR, cfg), min_bytes=20)

    download_via_modelscope_or_hfmirror(
        "Wan-AI/Wan2.2-TI2V-5B",
        "Wan2.2_VAE.pth",
        os.path.join(WAN22_DIR, "Wan2.2_VAE.pth"),
        min_bytes=2_700_000_000,
    )

    # 3. Wan2.2-TI2V-5B 3 DiT Shards -> stage in %TEMP% -> convert on-the-fly to BF16 on E:\
    shards = [
        ("diffusion_pytorch_model-00003-of-00003.safetensors", "diffusion_pytorch_model-00003-of-00003-bf16.safetensors", 170_000_000, 80_000_000),
        ("diffusion_pytorch_model-00001-of-00003.safetensors", "diffusion_pytorch_model-00001-of-00003-bf16.safetensors", 9_700_000_000, 4_800_000_000),
        ("diffusion_pytorch_model-00002-of-00003.safetensors", "diffusion_pytorch_model-00002-of-00003-bf16.safetensors", 9_900_000_000, 4_900_000_000),
    ]
    for src_fn, bf16_fn, min_src, min_bf16 in shards:
        dst_bf16 = os.path.join(WAN22_DIR, bf16_fn)
        if os.path.exists(dst_bf16) and os.path.getsize(dst_bf16) >= min_bf16:
            print(f"[SKIP cached] {dst_bf16} ({os.path.getsize(dst_bf16)/1e6:.1f} MB)", flush=True)
            continue
        os.makedirs(STAGE_TMP, exist_ok=True)
        staged_fp32 = os.path.join(STAGE_TMP, src_fn)
        download_via_modelscope_or_hfmirror("Wan-AI/Wan2.2-TI2V-5B", src_fn, staged_fp32, min_bytes=min_src)
        convert_safetensors_to_bf16(staged_fp32, dst_bf16)
        for p_clean in (staged_fp32, os.path.join(STAGE_TMP, "_ms_cache"), os.path.join(STAGE_TMP, "_ms_dl")):
            try:
                if os.path.isdir(p_clean):
                    shutil.rmtree(p_clean, ignore_errors=True)
                elif os.path.exists(p_clean):
                    os.remove(p_clean)
            except Exception:
                pass
        e_free = shutil.disk_usage("E:\\").free / 1e9
        c_free = shutil.disk_usage("C:\\").free / 1e9
        print(f"  [DISK] E_free={e_free:.2f} GB | C_free={c_free:.2f} GB", flush=True)

    shutil.rmtree(STAGE_TMP, ignore_errors=True)
    print(f"\n[ALL_NEURALSRENDER_MODELS_READY] Completed in {time.time()-t_all:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
