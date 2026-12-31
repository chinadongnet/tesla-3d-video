"""
Hybrid High-Speed ModelScope (60+ MB/s for 5GB VGGT-1B) + 12-Worker HF-Mirror Range Downloader
(`scripts/setup_route1_neural_models.py`):

  1. `YOLOPv2` (`models/yolopv2/yolopv2.pt`, 156.4 MB, already cached)
  2. `Orient-Anything` (`models/orient_anything/cropsmall_dino_weight.pt`, 91.5 MB via 12-stream hf-mirror)
  3. `Meta VGGT-1B` (`models/vggt_1b/model.safetensors`, 5026.4 MB via ModelScope 60+ MB/s CDN)
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
import os
import shutil
import subprocess
import time
from modelscope import model_file_download
import requests
from requests.adapters import HTTPAdapter

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(ROOT_DIR, "models")
THIRD_PARTY = os.path.join(ROOT_DIR, "third_party")


def download_hfmirror_pooled(repo_id: str, rel_file: str, dst_path: str, num_workers: int = 12):
    os.makedirs(os.path.dirname(dst_path), exist_ok=True)
    sess = requests.Session()
    adapter = HTTPAdapter(pool_connections=num_workers + 4, pool_maxsize=num_workers + 4, max_retries=3)
    sess.mount("https://", adapter)
    sess.mount("http://", adapter)
    sess.headers.update({"User-Agent": "Mozilla/5.0"})

    url = f"https://hf-mirror.com/{repo_id}/resolve/main/{rel_file}"
    r0 = sess.get(url, headers={"Range": "bytes=0-15"}, stream=True, timeout=20)
    final_url = r0.url
    cr = r0.headers.get("Content-Range", "")
    accept_ranges = (r0.status_code == 206) and ("/" in cr)
    total_size = int(cr.split("/")[-1]) if accept_ranges else int(r0.headers.get("Content-Length", "0"))
    r0.close()

    if os.path.exists(dst_path) and total_size > 0 and os.path.getsize(dst_path) == total_size:
        print(f"[SKIP cached] {dst_path} ({total_size/1e6:.1f} MB)", flush=True)
        return

    t0 = time.time()
    print(f"[HF-MIRROR x{num_workers}] {repo_id}/{rel_file} ({total_size/1e6:.1f} MB) -> {dst_path}", flush=True)
    if not accept_ranges or total_size < 2 * 1024 * 1024:
        r = sess.get(final_url, timeout=45)
        r.raise_for_status()
        open(dst_path, "wb").write(r.content)
        return

    chunk_sz = 2 * 1024 * 1024
    part_path = dst_path + ".part"
    with open(part_path, "wb") as f:
        f.truncate(total_size)

    ranges = [(s, min(total_size - 1, s + chunk_sz - 1)) for s in range(0, total_size, chunk_sz)]
    done_bytes = 0

    def _fetch(rng):
        s_b, e_b = rng
        for att in range(5):
            try:
                resp = sess.get(final_url, headers={"Range": f"bytes={s_b}-{e_b}"}, timeout=35)
                if resp.status_code in (200, 206) and len(resp.content) == (e_b - s_b + 1):
                    return s_b, resp.content
            except Exception:
                time.sleep(0.4 * (att + 1))
        raise RuntimeError(f"Failed range {s_b}-{e_b}")

    with open(part_path, "r+b") as fp:
        with ThreadPoolExecutor(max_workers=num_workers) as pool:
            futs = [pool.submit(_fetch, rg) for rg in ranges]
            for i, fut in enumerate(as_completed(futs), 1):
                sb, buf = fut.result()
                fp.seek(sb)
                fp.write(buf)
                done_bytes += len(buf)
                if i % 8 == 0 or done_bytes == total_size:
                    dt = max(0.1, time.time() - t0)
                    print(f"  [Orient-Anything] {done_bytes/1e6:.1f}/{total_size/1e6:.1f} MB ({done_bytes/1e6/dt:.2f} MB/s)", flush=True)

    os.replace(part_path, dst_path)
    print(f"[DONE] {dst_path} in {time.time()-t0:.1f}s", flush=True)


def fetch_ms_file(model_id: str, file_path: str, dst_path: str, min_mb: float = 0.0):
    os.makedirs(os.path.dirname(dst_path), exist_ok=True)
    if os.path.exists(dst_path) and os.path.getsize(dst_path) >= int(min_mb * 1e6):
        print(f"[SKIP cached] {dst_path} ({os.path.getsize(dst_path)/1e6:.1f} MB)", flush=True)
        return
    t0 = time.time()
    tmp_dir = os.path.join(MODELS_DIR, "_ms_stage")
    print(f"[MODELSCOPE 60MB/s] Pulling {model_id} :: {file_path} -> {dst_path} ...", flush=True)
    p = model_file_download(model_id=model_id, file_path=file_path, local_dir=tmp_dir)
    shutil.move(p, dst_path)
    dt = max(0.1, time.time() - t0)
    sz_mb = os.path.getsize(dst_path) / 1e6
    print(f"[DONE] {dst_path} ({sz_mb:.1f} MB in {dt:.1f}s, {sz_mb/dt:.1f} MB/s)", flush=True)


def main():
    # 1. Orient-Anything DINOv2-Small (91.5 MB, ultra-fast inference & download)
    for cfg_fn in ("config.json", "preprocessor_config.json"):
        download_hfmirror_pooled(
            "facebook/dinov2-small",
            cfg_fn,
            os.path.join(MODELS_DIR, "orient_anything", "dinov2_small_cfg", cfg_fn),
            num_workers=1,
        )
    download_hfmirror_pooled(
        "Viglong/Orient-Anything",
        "cropsmallEx03/dino_weight.pt",
        os.path.join(MODELS_DIR, "orient_anything", "cropsmall_dino_weight.pt"),
        num_workers=12,
    )

    # 2. Meta VGGT-1B (5026.4 MB via ModelScope high-speed mirror)
    fetch_ms_file(
        "facebook/VGGT-1B",
        "config.json",
        os.path.join(MODELS_DIR, "vggt_1b", "config.json"),
        min_mb=0.0,
    )
    fetch_ms_file(
        "facebook/VGGT-1B",
        "model.safetensors",
        os.path.join(MODELS_DIR, "vggt_1b", "model.safetensors"),
        min_mb=4900.0,
    )
    shutil.rmtree(os.path.join(MODELS_DIR, "_ms_stage"), ignore_errors=True)
    shutil.rmtree(os.path.join(MODELS_DIR, "_ms_probe"), ignore_errors=True)
    print("ALL_ROUTE1_MODELS_READY!", flush=True)


if __name__ == "__main__":
    main()
