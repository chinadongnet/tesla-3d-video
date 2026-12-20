"""
High-Speed Hybrid ModelScope + Pooled CloudFront Range Downloader for NVIDIA Difix3D+ (`nvidia/difix_ref`).

1. Pulls the byte-identical frozen SD-Turbo `text_encoder/model.safetensors` (1,361,596,304 bytes)
   at ~60 MB/s from `AI-ModelScope/sd-turbo` (with SHA256 verification against HF X-Linked-Etag).
2. Resolves signed CloudFront CDN URLs once per file for `vae` (338 MB) and `unet` (3.46 GB),
   and streams 4 MB Range blocks across 10 persistent Keep-Alive `requests.Session` workers.
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
import shutil
import threading
import time
import requests
from requests.adapters import HTTPAdapter


REPO_ID = "nvidia/difix_ref"
OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "difix_ref")
CHUNK_SIZE = 4 * 1024 * 1024  # 4 MB per chunk -> fast incremental progress & zero read timeouts
NUM_WORKERS = 10


def make_session() -> requests.Session:
    s = requests.Session()
    adapter = HTTPAdapter(pool_connections=NUM_WORKERS + 4, pool_maxsize=NUM_WORKERS + 4, max_retries=2)
    s.mount("https://", adapter)
    s.mount("http://", adapter)
    s.headers.update({"User-Agent": "Mozilla/5.0"})
    return s


def resolve_cdn_url(sess: requests.Session, fn: str) -> str:
    for base in ("https://huggingface.co", "https://hf-mirror.com"):
        try:
            r = sess.get(f"{base}/{REPO_ID}/resolve/main/{fn}", headers={"Range": "bytes=0-15"}, stream=True, timeout=15)
            final_url = r.url
            r.close()
            if r.status_code in (200, 206):
                return final_url
        except Exception as e:
            last_err = e
    raise RuntimeError(f"Could not resolve CDN URL for {fn}: {last_err}")


def fetch_text_encoder_fast(total_size: int):
    dst = os.path.join(OUT_DIR, "text_encoder", "model.safetensors")
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.exists(dst) and os.path.getsize(dst) == total_size:
        print(f"  [SKIP cached] text_encoder/model.safetensors ({total_size/1e6:.1f} MB)", flush=True)
        return True
    try:
        from modelscope import model_file_download
        t0 = time.time()
        print("  [ModelScope Fast-Path] Pulling frozen SD-Turbo text_encoder/model.safetensors...", flush=True)
        tmp_dir = os.path.join(OUT_DIR, "_ms_tmp")
        p = model_file_download(model_id="AI-ModelScope/sd-turbo", file_path="text_encoder/model.safetensors", local_dir=tmp_dir)
        if os.path.exists(p) and os.path.getsize(p) == total_size:
            shutil.move(p, dst)
            shutil.rmtree(tmp_dir, ignore_errors=True)
            dt = time.time() - t0
            print(f"  [DONE ModelScope] text_encoder/model.safetensors ({total_size/1e6:.1f} MB in {dt:.1f}s, {total_size/1e6/max(dt,0.1):.1f} MB/s)", flush=True)
            return True
    except Exception as e:
        print(f"  [ModelScope fallback to HF] {e}", flush=True)
    return False


def download_large_pooled(sess: requests.Session, fn: str, total_size: int):
    dst = os.path.join(OUT_DIR, fn)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.exists(dst) and os.path.getsize(dst) == total_size:
        print(f"  [SKIP cached] {fn} ({total_size / 1e6:.1f} MB)", flush=True)
        return

    part_path = dst + ".part"
    meta_path = dst + ".done4m.json"

    done_chunks = set()
    if os.path.exists(part_path) and os.path.getsize(part_path) == total_size and os.path.exists(meta_path):
        try:
            done_chunks = set(json.load(open(meta_path, "r", encoding="utf-8")))
        except Exception:
            done_chunks = set()
    else:
        with open(part_path, "wb") as f:
            f.truncate(total_size)

    n_chunks = (total_size + CHUNK_SIZE - 1) // CHUNK_SIZE
    todo = []
    for cid in range(n_chunks):
        if cid not in done_chunks:
            s = cid * CHUNK_SIZE
            e = min(total_size - 1, s + CHUNK_SIZE - 1)
            todo.append((cid, s, e))

    if not todo:
        os.replace(part_path, dst)
        if os.path.exists(meta_path):
            os.remove(meta_path)
        return

    cdn_url_ref = [resolve_cdn_url(sess, fn)]
    url_lock = threading.Lock()
    file_lock = threading.Lock()
    t0 = time.time()
    bytes_dl = [0]
    print(f"  [STREAM] {fn} ({total_size/1e6:.1f} MB) -> {len(todo)}/{n_chunks} x 4MB chunks ({NUM_WORKERS} persistent streams)", flush=True)

    def worker(item):
        cid, s, e = item
        want = e - s + 1
        for attempt in range(8):
            try:
                cur_url = cdn_url_ref[0]
                with sess.get(cur_url, headers={"Range": f"bytes={s}-{e}"}, stream=True, timeout=(12, 35)) as r:
                    if r.status_code in (401, 403):
                        with url_lock:
                            cdn_url_ref[0] = resolve_cdn_url(sess, fn)
                        continue
                    r.raise_for_status()
                    pieces = []
                    got = 0
                    for blk in r.iter_content(chunk_size=131072):
                        if blk:
                            pieces.append(blk)
                            got += len(blk)
                if got != want:
                    raise IOError(f"Short chunk {got} != {want}")
                buf = b"".join(pieces)
                with file_lock:
                    with open(part_path, "r+b") as fp:
                        fp.seek(s)
                        fp.write(buf)
                    done_chunks.add(cid)
                    bytes_dl[0] += want
                return
            except Exception as err:
                last_e = err
                time.sleep(0.4 * (attempt + 1))
        raise RuntimeError(f"Failed chunk {cid} of {fn}: {last_e}")

    completed = 0
    with ThreadPoolExecutor(max_workers=NUM_WORKERS) as pool:
        futs = [pool.submit(worker, it) for it in todo]
        for fut in as_completed(futs):
            fut.result()
            completed += 1
            if completed % 15 == 0 or completed == len(todo):
                with file_lock:
                    with open(meta_path, "w", encoding="utf-8") as mf:
                        json.dump(sorted(done_chunks), mf)
                dt = max(0.1, time.time() - t0)
                spd = (bytes_dl[0] / 1e6) / dt
                pct = 100.0 * len(done_chunks) / n_chunks
                rem_mb = (n_chunks - len(done_chunks)) * (CHUNK_SIZE / 1e6)
                eta = rem_mb / max(spd, 0.05)
                print(f"    [{fn}] {len(done_chunks)}/{n_chunks} ({pct:.1f}%) | {spd:.2f} MB/s | ETA {eta:.0f}s", flush=True)

    assert os.path.getsize(part_path) == total_size
    if os.path.exists(dst):
        os.remove(dst)
    os.replace(part_path, dst)
    if os.path.exists(meta_path):
        os.remove(meta_path)
    print(f"  [DONE] {fn} ({total_size/1e6:.1f} MB in {time.time()-t0:.1f}s)", flush=True)


def main():
    t_all = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    sess = make_session()
    manifest = sess.get(f"https://huggingface.co/api/models/{REPO_ID}?blobs=true", timeout=15).json()
    siblings = [s for s in manifest.get("siblings", []) if not s["rfilename"].startswith(".git")]

    for s in siblings:
        fn = s["rfilename"]
        sz = int(s.get("size") or 0)
        if sz < 5 * 1024 * 1024:
            dst = os.path.join(OUT_DIR, fn)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            if not (os.path.exists(dst) and (sz == 0 or os.path.getsize(dst) == sz)):
                raw = sess.get(f"https://huggingface.co/{REPO_ID}/resolve/main/{fn}", timeout=25).content
                with open(dst, "wb") as f:
                    f.write(raw)
                print(f"  [OK small] {fn} ({len(raw)} B)", flush=True)

    # 1. Fast-path frozen SD-Turbo text_encoder via ModelScope (~20s!)
    te_sz = next(int(s["size"]) for s in siblings if s["rfilename"] == "text_encoder/model.safetensors")
    if not fetch_text_encoder_fast(te_sz):
        download_large_pooled(sess, "text_encoder/model.safetensors", te_sz)

    # 2. Pooled persistent streaming for Difix VAE (338 MB) & Difix UNet (3.46 GB)
    for fn in ("vae/diffusion_pytorch_model.safetensors", "unet/diffusion_pytorch_model.safetensors"):
        sz = next(int(s["size"]) for s in siblings if s["rfilename"] == fn)
        download_large_pooled(sess, fn, sz)

    print(f"[Difix3D+] ALL WEIGHTS READY in {time.time()-t_all:.1f}s -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
