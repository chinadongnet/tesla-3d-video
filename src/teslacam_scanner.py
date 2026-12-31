"""
Fast TeslaCam USB / Local Directory Scanner & Event Metadata Indexer (`src/teslacam_scanner.py`).

Scans any TeslaCam root directory (e.g. `F:\\TeslaCam` containing `SavedClips`, `SentryClips`,
`RecentClips`, or any arbitrary folder containing `YYYY-MM-DD_HH-MM-SS-{front,back,left_repeater,right_repeater}.mp4`)
in < 0.4s using `os.scandir`, grouping 4-camera segments into events with `event.json` city/street/reason
metadata, `thumb.png` paths, and 3D cache status badges!
"""

import hashlib
import json
import os
import time
from typing import Dict, List, Optional


REASON_LABELS_CN = {
    "user_interaction_honk": "📣 鸣笛保存",
    "user_interaction_dashcam_launcher_action_tapped": "👆 手动点击保存",
    "user_interaction_dashcam_icon_tapped": "👆 图标点击保存",
    "user_interaction_dashcam_panel_save": "👆 面板保存",
    "sentry_aware_object_detection": "🛡️ 哨兵目标检测",
    "sentry_aware_accel": "🛡️ 哨兵震动触发",
    "aeb": "⚠️ 紧急制动触发",
}


def make_clip_id(clip_prefix: str, start_sec: float = 6.0, duration_sec: float = 20.0) -> str:
    """Deterministic cache slug for `(clip_prefix, start_sec, duration_sec)`."""
    norm = os.path.normcase(os.path.abspath(clip_prefix))
    key = f"{norm}|{start_sec:.1f}|{duration_sec:.1f}"
    h = hashlib.sha1(key.encode("utf-8")).hexdigest()[:10]
    base = os.path.basename(clip_prefix)
    return f"{base}_s{int(round(start_sec))}_d{int(round(duration_sec))}_{h}"


def _scan_4cam_segments_in_dir(folder: str) -> List[dict]:
    """Return sorted list of valid 4-camera segments inside `folder`."""
    try:
        entries = {e.name: e for e in os.scandir(folder) if e.is_file()}
    except OSError:
        return []

    segs = []
    suffix = "-front.mp4"
    for name, ent in entries.items():
        if not name.endswith(suffix):
            continue
        stem = name[: -len(suffix)]
        req = (f"{stem}-back.mp4", f"{stem}-left_repeater.mp4", f"{stem}-right_repeater.mp4")
        if all(r in entries for r in req):
            try:
                sz_mb = ent.stat().st_size / (1024 * 1024)
            except OSError:
                sz_mb = 0.0
            if sz_mb < 0.3:
                continue
            segs.append(
                {
                    "stem": stem,
                    "prefix": os.path.join(folder, stem),
                    "size_mb": round(sz_mb * 4.0, 1),
                }
            )
    segs.sort(key=lambda s: s["stem"])
    return segs


def _pick_event_trigger_segment(segs: List[dict], event_ts: str) -> int:
    """
    Pick the 1-minute segment containing or right before `event.json` timestamp
    (e.g. `"2026-12-13T16:07:12"` -> segment `2026-12-13_16-06-46`).
    """
    if not segs:
        return 0
    if not event_ts:
        return max(0, len(segs) - 2)
    # Convert `2026-12-13T16:07:12` -> `2026-12-13_16-07-12` for lexicographical comparison
    ts_key = event_ts.strip().replace("T", "_").replace(":", "-")[:19]
    chosen = 0
    for idx, s in enumerate(segs):
        if s["stem"] <= ts_key:
            chosen = idx
        else:
            break
    # If the trigger landed on a short (<25s / <65MB) final tail-flush segment, recommend the full 60s lead-up segment!
    if chosen == len(segs) - 1 and len(segs) >= 2 and float(segs[chosen].get("size_mb", 100.0)) < 65.0:
        chosen -= 1
    return chosen


def scan_teslacam_directory(
    scan_root: str,
    project_root: str,
    max_sentry_events: int = 200,
) -> dict:
    """
    Scan `scan_root` (e.g. `F:\\TeslaCam`, `F:\\TeslaCam\\SavedClips`, or a single event folder)
    and return structured categories, events, segments, and cached 3D scenes.
    """
    t0 = time.time()
    scan_root = os.path.abspath(scan_root.strip())
    if not os.path.exists(scan_root):
        return {"ok": False, "error": f"目录不存在或未挂载: {scan_root}", "events": []}

    # Discover all existing cached 3D scenes (`default_jiaoda` + `output/clip_cache/*/cache_info.json`)
    cached_prefixes: Dict[str, dict] = {}
    default_scene_p = os.path.join(project_root, "output", "real3d_city_jiaoda_mesh_scene.json")
    if os.path.exists(default_scene_p):
        try:
            meta0 = json.load(open(default_scene_p, "r", encoding="utf-8")).get("meta", {})
            cp0 = meta0.get("clip_path", "")
            has_nsr0 = os.path.exists(os.path.join(project_root, "output", "hd_rebake", "nsr_rebake_meta.json"))
            has_inu0 = os.path.exists(os.path.join(project_root, "output", "hd_rebake", "inurec_meta.json"))
            if cp0:
                cached_prefixes[os.path.normcase(os.path.abspath(cp0))] = {
                    "clip_id": "default_jiaoda",
                    "mode": "full_3d_ai",
                    "has_nsr_bake": has_nsr0,
                    "has_inurec": has_inu0,
                    "start_sec": float(meta0.get("start_sec", 6.0)),
                    "duration_sec": float(meta0.get("duration_sec", 20.0)),
                    "label": "⚡ Instant-NuRec 真3DGS · 默认" if has_inu0 else ("🌟 神经烘焙3D · 默认场景" if has_nsr0 else "8K超清精修 · 默认场景"),
                }
        except Exception:
            pass

    cache_root = os.path.join(project_root, "output", "clip_cache")
    if os.path.isdir(cache_root):
        for ent in os.scandir(cache_root):
            if not ent.is_dir():
                continue
            ready_p = os.path.join(ent.path, "cache_info.json")
            if os.path.exists(ready_p):
                try:
                    cinfo = json.load(open(ready_p, "r", encoding="utf-8"))
                    cp_k = os.path.normcase(os.path.abspath(cinfo["clip_prefix"]))
                    c_mode = str(cinfo.get("mode", "full_3d_ai"))
                    has_nsr = os.path.exists(os.path.join(ent.path, "nsr_rebake_meta.json"))
                    has_inu = os.path.exists(os.path.join(ent.path, "inurec_meta.json"))
                    prev_c = cached_prefixes.get(cp_k)
                    # Keep `default_jiaoda`; prefer `has_inurec` > `has_nsr_bake` > `full_3d_ai` > `fast_raw`
                    if prev_c:
                        if prev_c["clip_id"] == "default_jiaoda":
                            continue
                        prev_rank = 3 if prev_c.get("has_inurec") else (2 if prev_c.get("has_nsr_bake") else (1 if prev_c.get("mode") == "full_3d_ai" else 0))
                        cur_rank = 3 if has_inu else (2 if has_nsr else (1 if c_mode == "full_3d_ai" else 0))
                        if prev_rank > cur_rank:
                            continue
                    s0 = float(cinfo.get("start_sec", 6.0))
                    d0 = float(cinfo.get("duration_sec", 20.0))
                    if has_inu:
                        lbl = f"⚡ Instant-NuRec 3DGS ({s0:.0f}s-{s0+d0:.0f}s)"
                    elif has_nsr:
                        lbl = f"🌟 神经烘焙3D ({s0:.0f}s-{s0+d0:.0f}s)"
                    elif c_mode == "full_3d_ai":
                        lbl = f"已建3D世界 ({s0:.0f}s-{s0+d0:.0f}s)"
                    else:
                        lbl = f"已缓存原片 ({s0:.0f}s-{s0+d0:.0f}s)"
                    cached_prefixes[cp_k] = {
                        "clip_id": cinfo["clip_id"],
                        "mode": c_mode,
                        "has_nsr_bake": has_nsr,
                        "has_inurec": has_inu,
                        "start_sec": s0,
                        "duration_sec": d0,
                        "label": lbl,
                    }
                except Exception:
                    pass

    events: List[dict] = []
    total_segments = 0

    def _collect_event_folder(ev_dir: str, category: str):
        nonlocal total_segments
        segs = _scan_4cam_segments_in_dir(ev_dir)
        if not segs:
            return
        total_segments += len(segs)
        ev_json = os.path.join(ev_dir, "event.json")
        thumb_png = os.path.join(ev_dir, "thumb.png")
        meta = {}
        if os.path.exists(ev_json):
            try:
                meta = json.load(open(ev_json, "r", encoding="utf-8"))
            except Exception:
                meta = {}

        city = str(meta.get("city") or "").strip()
        street = str(meta.get("street") or "").strip()
        reason_raw = str(meta.get("reason") or "").strip()
        reason_cn = REASON_LABELS_CN.get(reason_raw, reason_raw or category)
        ev_ts = str(meta.get("timestamp") or "").strip()

        lat_val: Optional[float] = None
        lon_val: Optional[float] = None
        has_geo = False
        try:
            raw_lat = meta.get("est_lat")
            raw_lon = meta.get("est_lon")
            if raw_lat is not None and raw_lon is not None:
                la = float(raw_lat)
                lo = float(raw_lon)
                if -90.0 <= la <= 90.0 and -180.0 <= lo <= 180.0 and (abs(la) > 1e-6 or abs(lo) > 1e-6):
                    lat_val = round(la, 6)
                    lon_val = round(lo, 6)
                    has_geo = True
        except (TypeError, ValueError):
            pass

        rec_idx = _pick_event_trigger_segment(segs, ev_ts)
        has_cached_seg = False
        for idx, s in enumerate(segs):
            norm_p = os.path.normcase(os.path.abspath(s["prefix"]))
            if norm_p in cached_prefixes:
                s["cached"] = cached_prefixes[norm_p]
                has_cached_seg = True
                rec_idx = idx
            else:
                s["cached"] = None

        loc_title = " · ".join([x for x in (city, street) if x]) or os.path.basename(ev_dir)
        events.append(
            {
                "event_id": f"{category}_{os.path.basename(ev_dir)}",
                "category": category,
                "folder_name": os.path.basename(ev_dir),
                "title": loc_title,
                "city": city,
                "street": street,
                "lat": lat_val,
                "lon": lon_val,
                "has_geo": has_geo,
                "timestamp": ev_ts or segs[rec_idx]["stem"].replace("_", " "),
                "reason": reason_cn,
                "has_thumb": os.path.exists(thumb_png),
                "thumb_path": thumb_png if os.path.exists(thumb_png) else "",
                "has_cached": has_cached_seg,
                "recommended_idx": rec_idx,
                "segment_count": len(segs),
                "segments": segs,
            }
        )

    # Case 1: Standard TeslaCam root with `SavedClips`, `RecentClips`, `SentryClips`
    known_cats = [("SavedClips", "saved"), ("RecentClips", "recent"), ("SentryClips", "sentry")]
    found_standard = False
    for sub_name, cat_key in known_cats:
        sub_p = os.path.join(scan_root, sub_name)
        if not os.path.isdir(sub_p):
            continue
        found_standard = True
        # Direct segments in `RecentClips` (flat layout)
        flat_segs = _scan_4cam_segments_in_dir(sub_p)
        if flat_segs:
            # Group flat RecentClips by date-hour so 60 consecutive 1-min segments browse cleanly!
            by_hour: Dict[str, List[dict]] = {}
            for s in flat_segs:
                norm_p = os.path.normcase(os.path.abspath(s["prefix"]))
                s["cached"] = cached_prefixes.get(norm_p)
                hr_key = s["stem"][:13]  # `YYYY-MM-DD_HH`
                by_hour.setdefault(hr_key, []).append(s)
            total_segments += len(flat_segs)
            for hr_key in sorted(by_hour.keys(), reverse=True):
                g_segs = by_hour[hr_key]
                has_c = any(x["cached"] is not None for x in g_segs)
                events.append(
                    {
                        "event_id": f"recent_{hr_key}",
                        "category": "recent",
                        "folder_name": hr_key,
                        "title": f"循环录像 · {hr_key.replace('_', ' ')}:00",
                        "city": "",
                        "street": "",
                        "lat": None,
                        "lon": None,
                        "has_geo": False,
                        "timestamp": g_segs[-1]["stem"].replace("_", " "),
                        "reason": "🕒 循环行车录像",
                        "has_thumb": False,
                        "thumb_path": "",
                        "has_cached": has_c,
                        "recommended_idx": len(g_segs) - 1,
                        "segment_count": len(g_segs),
                        "segments": g_segs,
                    }
                )

        # Nested event folders (`SavedClips\YYYY-...`, `SentryClips\YYYY-...`)
        try:
            subdirs = sorted([e.path for e in os.scandir(sub_p) if e.is_dir()], reverse=True)
        except OSError:
            subdirs = []
        if cat_key == "sentry":
            subdirs = subdirs[:max_sentry_events]
        for sd in subdirs:
            _collect_event_folder(sd, cat_key)

    # Case 2: User pointed directly at `SavedClips`, a single event folder, or a custom clip folder
    if not found_standard:
        direct_segs = _scan_4cam_segments_in_dir(scan_root)
        if direct_segs:
            _collect_event_folder(scan_root, "custom")
        else:
            try:
                subdirs = sorted([e.path for e in os.scandir(scan_root) if e.is_dir()], reverse=True)
            except OSError:
                subdirs = []
            for sd in subdirs[:200]:
                _collect_event_folder(sd, "custom")

    # Sort so cached 3D scenes appear at top when viewing 'all', followed by newestSavedClips -> Recent -> Sentry
    cat_rank = {"saved": 0, "custom": 1, "recent": 2, "sentry": 3}
    events.sort(key=lambda e: (0 if e["has_cached"] else 1, cat_rank.get(e["category"], 9), e["folder_name"]))
    # Reverse within same rank so newest dates appear first (while keeping cached at top)
    cached_evs = [e for e in events if e["has_cached"]]
    other_evs = [e for e in events if not e["has_cached"]]
    other_evs.sort(key=lambda e: (-cat_rank.get(e["category"], 9), e["folder_name"]), reverse=True)
    # Put `saved` before `recent` before `sentry`, each newest-first:
    saved_evs = sorted([e for e in other_evs if e["category"] in ("saved", "custom")], key=lambda e: e["folder_name"], reverse=True)
    recent_evs = sorted([e for e in other_evs if e["category"] == "recent"], key=lambda e: e["folder_name"], reverse=True)
    sentry_evs = sorted([e for e in other_evs if e["category"] == "sentry"], key=lambda e: e["folder_name"], reverse=True)
    final_events = cached_evs + saved_evs + recent_evs + sentry_evs

    return {
        "ok": True,
        "scan_root": scan_root,
        "scan_ms": round((time.time() - t0) * 1000.0, 1),
        "total_events": len(final_events),
        "total_segments": total_segments,
        "counts": {
            "cached": len(cached_evs),
            "saved": sum(1 for e in final_events if e["category"] in ("saved", "custom")),
            "recent": sum(1 for e in final_events if e["category"] == "recent"),
            "sentry": sum(1 for e in final_events if e["category"] == "sentry"),
            "geolocated": sum(1 for e in final_events if e.get("has_geo")),
        },
        "events": final_events,
    }
