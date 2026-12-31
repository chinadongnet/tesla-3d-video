"""
NeuralSRender 5B World Model Showcase & Cross-Model Benchmark Page (`src/nsr_showcase_page.py`).
Served at `http://127.0.0.1:8766/nsr` by `scripts/fsd15_interactive_viewer.py`.
"""

NSR_PAGE_HTML = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Tesla FSD v15 · NeuralSRender 5B 实景世界模型与横评</title>
<style>
  :root {
    --bg: #060a11;
    --panel: rgba(13, 20, 34, 0.92);
    --border: rgba(96, 165, 250, 0.22);
    --text: #eef4ff;
    --muted: #93a8c7;
    --blue: #3b82f6;
    --emerald: #10b981;
    --amber: #f59e0b;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Microsoft YaHei", sans-serif;
    background: radial-gradient(circle at 18% 0%, #0e203d 0%, var(--bg) 52%);
    color: var(--text);
    min-height: 100vh;
    padding: 18px 24px 48px;
  }
  .topbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 14px;
    padding: 14px 20px;
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 16px;
    margin-bottom: 16px;
    flex-wrap: wrap;
  }
  .brand h1 {
    font-size: 19px;
    font-weight: 700;
    display: flex;
    align-items: center;
    gap: 10px;
    flex-wrap: wrap;
  }
  .badge {
    font-size: 11px;
    font-weight: 600;
    padding: 3px 10px;
    border-radius: 999px;
    background: rgba(16, 185, 129, 0.16);
    border: 1px solid rgba(52, 211, 153, 0.45);
    color: #6ee7b7;
  }
  .brand p { font-size: 12.5px; color: var(--muted); margin-top: 4px; }
  .nav-links { display: flex; gap: 9px; align-items: center; flex-wrap: wrap; }
  .btn {
    border: 1px solid var(--border);
    background: rgba(24, 36, 56, 0.90);
    color: var(--text);
    padding: 8px 14px;
    border-radius: 10px;
    font-size: 12.5px;
    font-weight: 600;
    cursor: pointer;
    text-decoration: none;
    transition: all 0.15s ease;
  }
  .btn:hover { background: rgba(59, 130, 246, 0.25); border-color: rgba(96, 165, 250, 0.65); }
  .btn.active {
    background: linear-gradient(135deg, #1d4ed8, #2563eb);
    border-color: #60a5fa;
    box-shadow: 0 0 18px rgba(59, 130, 246, 0.35);
  }
  .btn.emerald {
    background: linear-gradient(135deg, #065f46, #059669);
    border-color: #34d399;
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
  .grid-main {
    display: grid;
    grid-template-columns: minmax(0, 1fr);
    gap: 16px;
  }
  .card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 16px 18px;
  }
  .card h2 {
    font-size: 15px;
    font-weight: 700;
    margin-bottom: 6px;
    display: flex;
    align-items: center;
    gap: 8px;
  }
  .card .sub { font-size: 12.5px; color: var(--muted); margin-bottom: 12px; line-height: 1.5; }
  video {
    width: 100%;
    max-height: 68vh;
    background: #000;
    border-radius: 12px;
    border: 1px solid rgba(148, 163, 184, 0.2);
    display: block;
  }
  .metrics-row {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
    gap: 10px;
    margin-top: 14px;
  }
  .kpi {
    background: rgba(9, 15, 26, 0.85);
    border: 1px solid rgba(96, 165, 250, 0.16);
    border-radius: 12px;
    padding: 11px 14px;
  }
  .kpi .lbl { font-size: 11px; color: var(--muted); margin-bottom: 4px; }
  .kpi .val { font-size: 18px; font-weight: 700; color: #f8fafc; }
  .kpi .hint { font-size: 11px; color: #6ee7b7; margin-top: 3px; }
  .sheet-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(360px, 1fr));
    gap: 14px;
  }
  .sheet-box {
    background: rgba(9, 15, 26, 0.8);
    border: 1px solid rgba(96, 165, 250, 0.15);
    border-radius: 12px;
    overflow: hidden;
  }
  .sheet-box .hdr {
    padding: 9px 12px;
    font-size: 12px;
    font-weight: 600;
    color: #cfe0ff;
    border-bottom: 1px solid rgba(96, 165, 250, 0.12);
  }
  .sheet-box img {
    width: 100%;
    display: block;
    cursor: zoom-in;
  }
  table {
    width: 100%;
    border-collapse: collapse;
    font-size: 12.5px;
    margin-top: 10px;
  }
  th, td {
    padding: 9px 11px;
    text-align: center;
    border-bottom: 1px solid rgba(148, 163, 184, 0.14);
  }
  th { color: #bfdbfe; font-weight: 600; background: rgba(30, 58, 138, 0.22); }
  td:first-child, th:first-child { text-align: left; }
  tr.win td { background: rgba(16, 185, 129, 0.08); }
  .tag-win {
    font-size: 10.5px;
    padding: 2px 7px;
    border-radius: 6px;
    background: rgba(16, 185, 129, 0.2);
    color: #6ee7b7;
    margin-left: 6px;
  }
</style>
</head>
<body>
  <div class="topbar">
    <div class="brand">
      <h1>
        🌟 NeuralSRender 5B 实景世界模型展示与横评
        <span class="badge">Wan2.2-TI2V-5B · 主力底座</span>
      </h1>
      <p>本地 RTX PRO 4500 Blackwell (32 GB) 离线推理 · 2× SSAA 硬件 MRT 5通道 G-Buffer · 仅车身 PBR 融合</p>
    </div>
    <div class="nav-links">
      <a class="btn" href="/">← 返回 3D 实时世界</a>
      <a class="btn" href="/mrv">🧪 Route A (VACE)</a>
      <a class="btn" href="/tech">📖 技术与模型说明</a>
    </div>
  </div>

  <div class="controls-bar">
    <div class="tab-group" id="tab_group">
      <button class="btn active" data-tab="jiaoda_v2" onclick="selectTab('jiaoda_v2')">① 交大东路 v2（V5 车流 + 仅车身 PBR）</button>
      <button class="btn" data-tab="laiguangying_v2" onclick="selectTab('laiguangying_v2')">② 来广营北路 v2（通用管线泛化）</button>
      <button class="btn" data-tab="ab_cosmos" onclick="selectTab('ab_cosmos')">③ 横评：NeuralSRender 5B vs Cosmos 2.5</button>
      <button class="btn" data-tab="jiaoda_v1" onclick="selectTab('jiaoda_v1')">④ v1 消融存档（5-Ch vs 3-Ch）</button>
    </div>
    <div class="tab-group">
      <button id="btn_mode_compare" class="btn emerald" onclick="setVideoMode('compare')">🔀 四分屏同步对比</button>
      <button id="btn_mode_pure" class="btn" onclick="setVideoMode('pure')">🎬 纯世界模型成片</button>
    </div>
  </div>

  <div class="grid-main">
    <div class="card">
      <h2 id="panel_title">交大东路 v2 优化版（81 帧 · 5.06s @ 16fps · 832×480）</h2>
      <p class="sub" id="panel_desc">
        已修复原对比列 OpenGL 状态污染，切换至 V5 精准车流（`jiaoda_4dgs_clean.npz`），并采用「仅车身保留 Metallic/Roughness、路面/建筑/树木置零」混合 PBR 策略。
      </p>
      <video id="main_video" controls loop autoplay muted playsinline></video>
      <div class="metrics-row" id="kpi_row"></div>
    </div>

    <div class="card" id="bench_card" style="display:none">
      <h2>📊 81 帧同片段量化评测总表（北京交大东路 · 832×480）</h2>
      <p class="sub">所有模型使用同一段 `F:\TeslaCam` 3D 追尾 G-Buffer 序列评测；参考基线：OpenGL 原始清晰度 `290.6`，实拍前摄亮度 `106.7` / 饱和度 `26.3`。</p>
      <div style="overflow-x:auto">
        <table id="bench_table">
          <thead>
            <tr>
              <th>模型 / 版本</th>
              <th>清晰度 (Laplacian)</th>
              <th>亮度 / 饱和度</th>
              <th>3D Edge F1 (vs Normal)</th>
              <th>BaseColor 相关性 r</th>
              <th>时序帧间差 dL</th>
              <th>蓝车 Model Y (B-R)</th>
            </tr>
          </thead>
          <tbody></tbody>
        </table>
      </div>
    </div>

    <div class="card">
      <h2>🖼️ 关键帧与 G-Buffer 审计大图（点击新标签页看原图）</h2>
      <div class="sheet-grid" id="sheet_grid"></div>
    </div>
  </div>

<script>
const TABS = {
  jiaoda_v2: {
    title: '① 北京交大东路 v2 优化版（81 帧 · 5.06s @ 16fps · 832×480）',
    desc: '修复了 opengl_raw.mp4 双 WGL 上下文青色方块 Bug；从旧版密集 333 节点切换为 V5 精准车流（jiaoda_4dgs_clean.npz，84 节点）；并采用「仅车身保留 Metallic/Roughness，路面/楼宇/树木置零」混合 PBR 融合。',
    compare: '/nsr_media/jiaoda_v2_4panel',
    pure: '/nsr_media/jiaoda_v2_pure',
    metricsKey: 'jiaoda_v2',
    sheets: [
      { label: 'v2 四分屏关键帧对比（4路实拍 | OpenGL | G-Buffer | NeuralSRender v2）', src: '/nsr_media/jiaoda_v2_sheet' },
      { label: 'v2 5通道 G-Buffer 审计图（仅车辆保留 PBR + 修复 OpenGL 对比列）', src: '/nsr_media/jiaoda_v2_gbuf' },
    ],
  },
  laiguangying_v2: {
    title: '② 北京来广营北路 v2 通用泛化实测（81 帧 · 5.06s @ 16fps · 832×480）',
    desc: '零手工硬编码场景！直接从任意扫描生成的 output/clip_cache/3dai_* 导出对齐 G-Buffer（无交大假树/假单车），验证 NeuralSRender 5B 对任意 F:\\TeslaCam 晴朗开阔路段的一键泛化能力。',
    compare: '/nsr_media/lgy_v2_4panel',
    pure: '/nsr_media/lgy_v2_pure',
    metricsKey: 'laiguangying_v2',
    sheets: [
      { label: '来广营北路 四分屏关键帧对比（晴朗蓝天秋日宽阔道路）', src: '/nsr_media/lgy_v2_sheet' },
      { label: '来广营北路 5通道 G-Buffer 审计图（通用 clip_cache 管线）', src: '/nsr_media/lgy_v2_gbuf' },
    ],
  },
  ab_cosmos: {
    title: '③ 双世界模型横评：NeuralSRender 5B vs NVIDIA Cosmos-Transfer2.5-2B',
    desc: '同一段北京交大东路 81 帧 3D 追尾 G-Buffer 输入。NeuralSRender 5B 写实重绘与自动补天空完胜；Cosmos-Transfer2.5-2B 显存更低（12.02 GB）、色彩忠实且零标线幻觉，但受限于保守 blur=0.75 权重仍留有黑天空。',
    compare: '/nsr_media/ab_cosmos_mp4',
    pure: '/nsr_media/cosmos_pure',
    metricsKey: 'cosmos_v1',
    showBench: true,
    sheets: [
      { label: '4列终极横评（4路实拍 | 3D BaseColor | NeuralSRender 5B | Cosmos-T2.5-2B）', src: '/nsr_media/ab_cosmos_sheet' },
      { label: 'Cosmos-Transfer2.5-2B 独立审计图（depth=0.25 + blur=0.75, gs=2.5）', src: '/nsr_media/cosmos_sheet' },
    ],
  },
  jiaoda_v1: {
    title: '④ v1 消融存档：5-Ch Official vs 3-Ch Tuned ZeroMat',
    desc: '旧版密集交大场景下的通道消融结果，直观证明 3-Ch ZeroMat 亮度更自然且大幅减少黄线幻觉，而 5-Ch 保留了深蓝 Model Y 车漆反光——这也直接催生了 v2 的「仅车身保留 PBR」方案。',
    compare: '/nsr_media/jiaoda_v1_master_mp4',
    pure: '/nsr_media/jiaoda_v1_3ch_mp4',
    metricsKey: 'jiaoda_v1_3ch',
    showBench: true,
    sheets: [
      { label: 'v1 4列主对比图（4路实拍 | 旧 OpenGL | 3-Ch Tuned | 5-Ch Official）', src: '/nsr_media/jiaoda_v1_master_sheet' },
      { label: 'v1 5通道 G-Buffer 审计图（路面/墙面含 PBR 导致轻微黄线幻觉）', src: '/nsr_media/jiaoda_v1_gbuf' },
    ],
  },
};

let currentTab = 'jiaoda_v2';
let videoMode = 'compare';
let metricsData = {};

function fmt(v, d = 1) { return (v === undefined || v === null) ? '--' : Number(v).toFixed(d); }

function renderKPIs(tabCfg) {
  const m = (metricsData.variants || {})[tabCfg.metricsKey];
  const row = document.getElementById('kpi_row');
  if (!m) { row.innerHTML = ''; return; }
  const items = [
    { lbl: '清晰度 (Laplacian Var)', val: fmt(m.sharpness, 1), hint: `OpenGL 原生: ${fmt(m.gl_sharpness, 1)}` },
    { lbl: '亮度 / 饱和度', val: `${fmt(m.lum, 1)} / ${fmt(m.sat, 1)}`, hint: `实拍前摄: ${fmt(m.gt_lum, 1)} / ${fmt(m.gt_sat, 1)}` },
    { lbl: '3D 几何 Edge F1 (vs Normal)', val: fmt(m.f1_normal, 3), hint: '越高越锁死 3D 轮廓' },
    { lbl: 'BaseColor 相关性 r', val: fmt(m.bc_corr, 3), hint: m.bc_corr < 0.4 ? '强写实重绘' : '偏保守贴近原图' },
    { lbl: '时序帧间差 dL', val: fmt(m.temporal_dl, 2), hint: '平稳运动参考 5–12' },
    { lbl: '蓝色 Model Y (B-R)', val: (m.ego_br >= 0 ? '+' : '') + fmt(m.ego_br, 1), hint: '越正蓝漆越鲜明' },
  ];
  row.innerHTML = items.map(it => `<div class="kpi"><div class="lbl">${it.lbl}</div><div class="val">${it.val}</div><div class="hint">${it.hint}</div></div>`).join('');
}

function renderBenchTable() {
  const tbody = document.querySelector('#bench_table tbody');
  const rows = (metricsData.table || []);
  tbody.innerHTML = rows.map(r => `
    <tr class="${r.winner ? 'win' : ''}">
      <td><b>${r.name}</b>${r.winner ? '<span class="tag-win">推荐主力</span>' : ''}</td>
      <td>${fmt(r.sharpness, 1)}</td>
      <td>${fmt(r.lum, 1)} / ${fmt(r.sat, 1)}</td>
      <td>${fmt(r.f1_normal, 3)}</td>
      <td>${fmt(r.bc_corr, 3)}</td>
      <td>${fmt(r.temporal_dl, 2)}</td>
      <td>${(r.ego_br >= 0 ? '+' : '') + fmt(r.ego_br, 1)}</td>
    </tr>
  `).join('');
}

function updateVideo() {
  const cfg = TABS[currentTab];
  const src = videoMode === 'pure' ? cfg.pure : cfg.compare;
  const v = document.getElementById('main_video');
  if (v.getAttribute('src') !== src) {
    v.setAttribute('src', src);
    v.load();
    v.play().catch(() => {});
  }
  document.getElementById('btn_mode_compare').classList.toggle('emerald', videoMode === 'compare');
  document.getElementById('btn_mode_pure').classList.toggle('emerald', videoMode === 'pure');
}

function setVideoMode(mode) {
  videoMode = mode;
  updateVideo();
}

function selectTab(key) {
  currentTab = key;
  document.querySelectorAll('#tab_group .btn').forEach(b => b.classList.toggle('active', b.dataset.tab === key));
  const cfg = TABS[key];
  document.getElementById('panel_title').textContent = cfg.title;
  document.getElementById('panel_desc').textContent = cfg.desc;
  document.getElementById('bench_card').style.display = cfg.showBench ? 'block' : 'none';
  document.getElementById('sheet_grid').innerHTML = cfg.sheets.map(s => `
    <div class="sheet-box">
      <div class="hdr">${s.label}</div>
      <a href="${s.src}" target="_blank"><img src="${s.src}" loading="lazy" alt="${s.label}" /></a>
    </div>
  `).join('');
  renderKPIs(cfg);
  updateVideo();
}

fetch('/api/nsr_metrics').then(r => r.json()).then(d => {
  metricsData = d || {};
  renderBenchTable();
  renderKPIs(TABS[currentTab]);
}).catch(() => {});

selectTab('jiaoda_v2');
</script>
</body>
</html>
"""
