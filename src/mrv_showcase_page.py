"""
Route A (`mini-reality-view` Paradigm) Showcase Page (`src/mrv_showcase_page.py`).
Served at `http://127.0.0.1:8766/mrv` by `scripts/fsd15_interactive_viewer.py`.
"""

MRV_PAGE_HTML = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Tesla FSD v15 Reality View · Route A (3-Layer 3DGS + Wan2.1-VACE)</title>
<style>
  :root {
    --bg: #070b12;
    --panel: rgba(14, 21, 34, 0.90);
    --border: rgba(105, 155, 235, 0.22);
    --text: #eef4ff;
    --muted: #93a8c7;
    --accent: #3b82f6;
    --accent-2: #10b981;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Microsoft YaHei", sans-serif;
    background: radial-gradient(circle at 20% 0%, #101e36 0%, var(--bg) 55%);
    color: var(--text);
    min-height: 100vh;
    padding: 20px 26px 48px;
  }
  .topbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
    padding: 14px 20px;
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 16px;
    margin-bottom: 18px;
    flex-wrap: wrap;
  }
  .brand h1 {
    font-size: 20px;
    font-weight: 700;
    letter-spacing: 0.2px;
    display: flex;
    align-items: center;
    gap: 10px;
  }
  .badge {
    font-size: 11px;
    font-weight: 600;
    padding: 3px 9px;
    border-radius: 999px;
    background: rgba(16, 185, 129, 0.18);
    border: 1px solid rgba(52, 211, 153, 0.45);
    color: #6ee7b7;
  }
  .brand p {
    font-size: 12.5px;
    color: var(--muted);
    margin-top: 4px;
  }
  .nav-links {
    display: flex;
    gap: 10px;
    align-items: center;
    flex-wrap: wrap;
  }
  .btn {
    border: 1px solid var(--border);
    background: rgba(25, 37, 58, 0.85);
    color: var(--text);
    padding: 8px 14px;
    border-radius: 10px;
    font-size: 13px;
    font-weight: 600;
    cursor: pointer;
    text-decoration: none;
    transition: all 0.15s ease;
  }
  .btn:hover { background: rgba(59, 130, 246, 0.24); border-color: rgba(96, 165, 250, 0.6); }
  .btn.active {
    background: linear-gradient(135deg, #1d4ed8, #2563eb);
    border-color: #60a5fa;
    box-shadow: 0 0 18px rgba(59, 130, 246, 0.35);
  }
  .controls-bar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
    flex-wrap: wrap;
    margin-bottom: 14px;
  }
  .tab-group { display: flex; gap: 8px; flex-wrap: wrap; }
  .card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 16px;
    margin-bottom: 18px;
  }
  .card-title {
    font-size: 14px;
    font-weight: 700;
    margin-bottom: 12px;
    color: #dbeafe;
    display: flex;
    justify-content: space-between;
    align-items: center;
  }
  .video-wrap {
    width: 100%;
    background: #000;
    border-radius: 12px;
    overflow: hidden;
    border: 1px solid rgba(255,255,255,0.08);
  }
  video {
    width: 100%;
    display: block;
    max-height: 70vh;
    object-fit: contain;
    background: #000;
  }
  .metrics-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
    gap: 12px;
    margin-bottom: 18px;
  }
  .metric-box {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 13px 15px;
  }
  .metric-label { font-size: 11.5px; color: var(--muted); }
  .metric-value { font-size: 20px; font-weight: 700; margin-top: 5px; color: #f8fbff; }
  .metric-sub { font-size: 11px; color: #7da0d0; margin-top: 2px; }
  .audit-img {
    width: 100%;
    border-radius: 12px;
    border: 1px solid rgba(255,255,255,0.08);
    display: block;
  }
  .arch-row {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    gap: 12px;
  }
  .arch-step {
    background: rgba(9, 15, 25, 0.72);
    border: 1px solid rgba(96, 165, 250, 0.22);
    border-radius: 12px;
    padding: 12px 14px;
  }
  .arch-step h3 { font-size: 13px; color: #93c5fd; margin-bottom: 5px; }
  .arch-step p { font-size: 12px; color: var(--muted); line-height: 1.5; }
</style>
</head>
<body>
  <div class="topbar">
    <div class="brand">
      <h1>
        🚀 Reality View · Route A
        <span class="badge">mini-reality-view 范式 · 零孔洞三层融合</span>
      </h1>
      <p>3 层 3D 控制图（Y=0 实拍路面正射 + 去雾 VGGT-1B 3DGS 动态车 + 深蓝 Model Y） → Wan2.1-VACE-1.3B 视频扩散补全（832×480 @ 16 FPS）</p>
    </div>
    <div class="nav-links">
      <a class="btn" href="/">← 返回 3D 交互世界</a>
      <a class="btn" href="/tech">技术架构说明</a>
    </div>
  </div>

  <div class="controls-bar">
    <div class="tab-group" id="clipTabs">
      <button class="btn active" data-clip="jiaoda">北京 · 交大东路</button>
      <button class="btn" data-clip="laiguangying">北京 · 来广营北路</button>
    </div>
    <div class="tab-group" id="modeTabs">
      <button class="btn active" data-mode="panel">三栏同步对比 (3-Panel)</button>
      <button class="btn" data-mode="output">全屏 Reality View 输出</button>
      <button class="btn" data-mode="control">三层 3D 条件图</button>
      <button class="btn" data-mode="front">原始前摄</button>
    </div>
  </div>

  <div class="metrics-grid" id="metricsGrid">
    <div class="metric-box"><div class="metric-label">分辨率 / 帧率</div><div class="metric-value">—</div><div class="metric-sub">加载中…</div></div>
    <div class="metric-box"><div class="metric-label">路面实心覆盖率</div><div class="metric-value">—</div><div class="metric-sub">加载中…</div></div>
    <div class="metric-box"><div class="metric-label">静态 3D 点云</div><div class="metric-value">—</div><div class="metric-sub">加载中…</div></div>
    <div class="metric-box"><div class="metric-label">VACE 生成耗时</div><div class="metric-value">—</div><div class="metric-sub">加载中…</div></div>
    <div class="metric-box"><div class="metric-label">峰值显存 (VRAM)</div><div class="metric-value">—</div><div class="metric-sub">加载中…</div></div>
  </div>

  <div class="card">
    <div class="card-title">
      <span id="playerTitle">正在加载实景视频…</span>
      <span id="playerMeta" style="font-size:12px;color:#93a8c7;"></span>
    </div>
    <div class="video-wrap">
      <video id="mainVideo" controls autoplay loop muted playsinline preload="auto"></video>
    </div>
  </div>

  <div class="card">
    <div class="card-title">
      <span>4 时刻关键帧对比审计表</span>
      <span style="font-size:12px;color:#93a8c7;">Real Front Cam | 3-Layer Control + Model Y | Route A Output</span>
    </div>
    <img id="auditImg" class="audit-img" alt="4-timestamp visual audit" />
  </div>

  <div class="card">
    <div class="card-title"><span>Route A 核心三层管线（为何彻底替代 DGGT + Difix3D+）</span></div>
    <div class="arch-row">
      <div class="arch-step">
        <h3>Layer 1 · 零孔洞 Y=0 路面正射</h3>
        <p>利用 ±3.5s 扩展轨迹与 SegFormer-B2 地面掩码，把前后帧真实柏油路、虚线/实线、自行车道标识反投影到 Y=0 世界正射图，彻底杜绝黑洞路面与幻觉斑马线。</p>
      </div>
      <div class="arch-step">
        <h3>Layer 2 · 去雾 VGGT-1B 3DGS</h3>
        <p>前摄 24 关键帧重建上方建筑、行道树与动态车辆；侧视中继器仅保留道路外侧远景结构，配合光栅器 near_z=4.2m 彻底消灭追尾四角灰雾。</p>
      </div>
      <div class="arch-step">
        <h3>Layer 3 · 深蓝 Model Y 硬锚点</h3>
        <p>ModernGL 实时渲染高精深蓝金属漆 Model Y（含转动/转向轮毂与刹车灯），深度遮挡合成后锁定在 VACE inactive 区域，并柔和羽化回贴保持车身锐利。</p>
      </div>
      <div class="arch-step">
        <h3>Wan2.1-VACE-1.3B + 实拍参考帧</h3>
        <p>仅对天空与未观测盲区执行视频级时空扩散补全（inpaint_holes_lock_ego），配合中帧真实前摄 reference_images 锚定北京冬日光影与街景纹理。</p>
      </div>
    </div>
  </div>

<script>
let allMetrics = {};
let curClip = "jiaoda";
let curMode = "panel";

const CLIP_TITLES = {
  jiaoda: "北京 · 交大东路",
  laiguangying: "北京 · 来广营北路",
};
const MODE_FILES = {
  panel: "panel_mp4",
  output: "output_mp4",
  control: "control_mp4",
  front: "front_mp4",
};
const MODE_LABELS = {
  panel: "三栏同步对比 (3-Panel)",
  output: "全屏 Reality View 输出",
  control: "三层 3D 条件图",
  front: "原始前摄",
};

function render() {
  const m = allMetrics[curClip];
  if (!m) {
    document.getElementById("playerTitle").textContent = "暂无该片段生成结果";
    return;
  }
  const fname = m[MODE_FILES[curMode]];
  const vid = document.getElementById("mainVideo");
  const nextSrc = "/mrv_media/" + encodeURIComponent(fname);
  if (vid.getAttribute("src") !== nextSrc) {
    vid.setAttribute("src", nextSrc);
    vid.load();
    vid.play().catch(() => {});
  }
  document.getElementById("playerTitle").textContent = `${CLIP_TITLES[curClip] || curClip} — ${MODE_LABELS[curMode]}`;
  document.getElementById("playerMeta").textContent = `${m.arm_label || m.arm} · ${m.num_frames}f · ${m.duration_sec}s @ ${m.fps} fps`;
  document.getElementById("auditImg").src = "/mrv_media/" + encodeURIComponent(m.audit_jpg);

  const obsPct = (Number(m.obs_alpha_mean || 0) * 100).toFixed(1) + "%";
  const grid = document.getElementById("metricsGrid");
  grid.innerHTML = `
    <div class="metric-box"><div class="metric-label">分辨率 / 帧率</div><div class="metric-value">${m.resolution}</div><div class="metric-sub">${m.num_frames} 帧 · ${m.duration_sec}s @ ${m.fps} FPS</div></div>
    <div class="metric-box"><div class="metric-label">已观测 3D 覆盖率</div><div class="metric-value">${obsPct}</div><div class="metric-sub">3-Layer 建图耗时 ${m.build_sec}s</div></div>
    <div class="metric-box"><div class="metric-label">静态 3DGS 点数</div><div class="metric-value">${Number(m.static_splats || 0).toLocaleString()}</div><div class="metric-sub">含前摄 24 关键帧动态车辆</div></div>
    <div class="metric-box"><div class="metric-label">VACE 生成耗时</div><div class="metric-value">${m.gen_sec}s</div><div class="metric-sub">${m.sec_per_frame}s / 帧 · ${m.steps} 步 (cfg=${m.guidance})</div></div>
    <div class="metric-box"><div class="metric-label">峰值显存 (VRAM)</div><div class="metric-value">${m.peak_vram_gb} GB</div><div class="metric-sub">RTX PRO 4500 Blackwell 32GB</div></div>
  `;
}

document.querySelectorAll("#clipTabs .btn").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("#clipTabs .btn").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    curClip = btn.dataset.clip;
    render();
  });
});

document.querySelectorAll("#modeTabs .btn").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("#modeTabs .btn").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    curMode = btn.dataset.mode;
    render();
  });
});

fetch("/api/mrv_metrics", { cache: "no-store" })
  .then(r => r.json())
  .then(data => {
    allMetrics = data || {};
    if (!allMetrics[curClip]) {
      const keys = Object.keys(allMetrics);
      if (keys.length) curClip = keys[0];
    }
    render();
  })
  .catch(err => {
    document.getElementById("playerTitle").textContent = "加载指标失败: " + err;
  });
</script>
</body>
</html>
"""
