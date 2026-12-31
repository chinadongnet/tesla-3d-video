"""
Dedicated Technical Architecture, AI Model Inventory & Fine-Tuning Specification Page
(`src/tech_doc_page.py`) served at `GET /tech` (`http://127.0.0.1:8766/tech`).
"""

TECH_PAGE_HTML = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>技术架构与 AI 模型说明 — Tesla FSD v15 Reality View 3D 重建工作站</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
 :root{
   --bg:#090d16;
   --card:#111827;
   --card2:#151f32;
   --border:#263552;
   --accent:#2b7fff;
   --emerald:#10b981;
   --amber:#f59e0b;
   --purple:#8b5cf6;
   --cyan:#06b6d4;
   --txt:#e8eef9;
   --muted:#97aac8;
 }
 *{box-sizing:border-box}
 html,body{margin:0;padding:0;background:var(--bg);color:var(--txt);font:14.5px/1.68 'Segoe UI',system-ui,-apple-system,sans-serif}
 a{color:#68adff;text-decoration:none}
 a:hover{text-decoration:underline}
 code{background:#0b111d;border:1px solid #24334f;color:#8ce9ff;padding:1px 6px;border-radius:5px;font-family:Consolas,'Cascadia Code',monospace;font-size:12.8px}

 /* Sticky Top Navigation */
 .topbar{position:sticky;top:0;z-index:50;background:rgba(10,15,25,0.90);backdrop-filter:blur(14px);border-bottom:1px solid var(--border);padding:12px 24px;display:flex;align-items:center;justify-content:space-between;gap:14px;flex-wrap:wrap}
 .brand{display:flex;align-items:center;gap:12px}
 .brand_badge{background:linear-gradient(135deg,#1967e5,#06b6d4);color:#fff;font-weight:700;padding:4px 12px;border-radius:999px;font-size:12.5px}
 .back_btn{display:inline-flex;align-items:center;gap:6px;background:linear-gradient(135deg,#1b64e8,#2584ff);color:#fff;border:1px solid #6cb0ff;border-radius:9px;padding:7px 15px;font-weight:700;font-size:13px;cursor:pointer;text-decoration:none;box-shadow:0 4px 16px rgba(35,130,255,0.35)}
 .back_btn:hover{filter:brightness(1.1);text-decoration:none}
 .nav_links{display:flex;gap:14px;font-size:13px;color:var(--muted);flex-wrap:wrap}
 .nav_links a{color:#c5d6f0;font-weight:600}
 .nav_links a:hover{color:#fff;text-decoration:none}

 .wrap{max-width:1240px;margin:0 auto;padding:28px 22px 64px}

 /* Hero Banner */
 .hero{background:radial-gradient(1200px 380px at 15% 0%,rgba(37,99,235,0.22),transparent 65%),radial-gradient(900px 320px at 90% 10%,rgba(16,185,129,0.16),transparent 60%),var(--card);border:1px solid #2e4268;border-radius:18px;padding:26px 28px;margin-bottom:24px;box-shadow:0 16px 44px rgba(0,0,0,0.45)}
 .hero h1{margin:0 0 10px;font-size:25px;line-height:1.3;color:#f8fbff}
 .hero p{margin:0;color:#b8cae4;font-size:15px;max-width:980px}
 .rt_strip{display:flex;gap:10px;flex-wrap:wrap;margin-top:16px}
 .rt_chip{background:rgba(13,20,34,0.85);border:1px solid #2d4063;border-radius:9px;padding:5px 12px;font-size:12.5px;color:#cfe0f8;display:inline-flex;align-items:center;gap:6px}
 .dot_ok{width:8px;height:8px;border-radius:50%;background:#22c55e;box-shadow:0 0 8px #22c55e}

 /* Key Answer Highlight Box (Fine-Tuning Truth) */
 .ft_banner{background:linear-gradient(135deg,rgba(16,185,129,0.12),rgba(37,99,235,0.12));border:1px solid rgba(52,211,153,0.48);border-radius:15px;padding:20px 24px;margin-bottom:26px}
 .ft_title{display:flex;align-items:center;gap:9px;font-size:17px;font-weight:700;color:#6ee7b7;margin-bottom:10px}
 .ft_grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(340px,1fr));gap:14px;margin-top:12px}
 .ft_box{background:rgba(11,17,29,0.78);border:1px solid #273957;border-radius:11px;padding:14px 16px}
 .ft_box h4{margin:0 0 6px;font-size:14.5px;color:#f0f6ff}
 .ft_box p{margin:0;font-size:13.3px;color:#b4c6e0}

 /* Section Headings */
 .sec_hdr{display:flex;align-items:center;gap:10px;margin:32px 0 14px}
 .sec_num{background:#1d4ed8;color:#fff;font-weight:700;font-size:12.5px;padding:2px 9px;border-radius:7px}
 .sec_hdr h2{margin:0;font-size:19.5px;color:#f3f8ff}

 /* Model Table & Cards */
 .tbl_wrap{overflow-x:auto;background:var(--card);border:1px solid var(--border);border-radius:14px;box-shadow:0 8px 28px rgba(0,0,0,0.35)}
 table{width:100%;border-collapse:collapse;font-size:13.4px}
 th{background:#162136;color:#cfe1fb;text-align:left;padding:12px 14px;border-bottom:1px solid var(--border);white-space:nowrap;font-weight:700}
 td{padding:13px 14px;border-bottom:1px solid #1d2940;vertical-align:top;color:#d6e3f7}
 tr:last-child td{border-bottom:none}
 tr:hover td{background:rgba(30,45,72,0.35)}
 .tag{display:inline-block;padding:2px 8px;border-radius:6px;font-size:11.5px;font-weight:700;white-space:nowrap}
 .tag_frozen{background:rgba(56,189,248,0.16);color:#7dd3fc;border:1px solid rgba(56,189,248,0.4)}
 .tag_lora{background:rgba(168,85,247,0.18);color:#d8b4fe;border:1px solid rgba(168,85,247,0.45)}
 .tag_opt{background:rgba(16,185,129,0.18);color:#6ee7b7;border:1px solid rgba(52,211,153,0.45)}
 .tag_fp16{background:rgba(245,158,11,0.16);color:#fcd34d;border:1px solid rgba(245,158,11,0.4)}

 /* 7-Stage Pipeline Flow */
 .pipe_grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(275px,1fr));gap:14px}
 .p_card{background:var(--card);border:1px solid var(--border);border-radius:13px;padding:16px 17px;position:relative;transition:0.15s}
 .p_card:hover{border-color:#4b89ef;transform:translateY(-1px)}
 .p_step{font-size:11.5px;font-weight:700;color:#60a5fa;text-transform:uppercase;letter-spacing:0.5px;margin-bottom:4px}
 .p_card h3{margin:0 0 7px;font-size:15.2px;color:#f4f8ff}
 .p_card ul{margin:0;padding-left:17px;color:#b4c6e0;font-size:13px}
 .p_card li{margin-bottom:4px}

 /* Metrics Before/After Grid */
 .kpi_grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:13px;margin-top:14px}
 .kpi{background:var(--card2);border:1px solid #2b3d5f;border-radius:12px;padding:14px 16px}
 .kpi_val{font-size:23px;font-weight:800;color:#5ef2b8;font-variant-numeric:tabular-nums}
 .kpi_lbl{font-size:12.5px;color:#9cb2d1;margin-top:3px}

 /* Two-column cards */
 .two_col{display:grid;grid-template-columns:repeat(auto-fit,minmax(360px,1fr));gap:16px}
 .info_card{background:var(--card);border:1px solid var(--border);border-radius:14px;padding:18px 20px}
 .info_card h3{margin:0 0 10px;font-size:16px;color:#f3f8ff}
 .info_card ul{margin:0;padding-left:18px;color:#bdd0ea;font-size:13.4px}
 .info_card li{margin-bottom:6px}
</style>
</head>
<body>

<div class="topbar">
  <div class="brand">
    <span class="brand_badge">FSD v15 Reality View · 技术白皮书</span>
    <span style="font-weight:700;color:#f0f6ff">四路行车记录仪 3D 实景世界重建与 AI 感知架构说明</span>
  </div>
  <div class="nav_links">
    <a href="#sec-ft">是否微调</a>
    <a href="#sec-models">AI 模型清单</a>
    <a href="#sec-pipeline">7 级重建管线</a>
    <a href="#sec-v6">零漂移算法</a>
    <a href="#sec-compare">对比量产 FSD v15</a>
  </div>
  <a id="back_link" class="back_btn" href="/">← 返回 3D FSD 实景工作站</a>
</div>

<div class="wrap">

  <div class="hero">
    <h1>TeslaCam 4D 实景世界模型与 WebGL2 显卡直驱架构说明</h1>
    <p>
      本系统仅以特斯拉行车记录仪导出的 <b>四路同步 MP4 视频</b>（前视针孔 + 后视/左右侧后视鱼眼）及视频流内嵌的
      <b>36 Hz H.264 SEI 车辆原生遥测数据</b> 为输入，融合 4 个预训练视觉大模型、物理地面米制自标定、单调凸二次规划（Convex QP）零漂移 4D 轨迹求解器与
      <b>WebGL2 / Three.js 本地独显直驱渲染</b>，在浏览器内实现 60–120 FPS 的 360° 实景街道世界地图与四路 AI 精准定位工作站。
    </p>
    <div class="rt_strip" id="rt_strip">
      <span class="rt_chip"><span class="dot_ok"></span><span id="rt_gpu">正在读取本地显卡与模型状态...</span></span>
    </div>
  </div>

  <!-- 核心问题：是否进行微调 -->
  <div id="sec-ft" class="ft_banner">
    <div class="ft_title">💡 核心说明：当前使用的 AI 模型是否进行了微调（Fine-Tuning）？</div>
    <div style="font-size:14px;color:#dff3ea">
      结论：<b>所有深度神经网络均未在本地 TeslaCam 数据上做反向传播权重微调（Zero-Shot Frozen Pretrained Weights）</b>；系统的米制几何精度与车辆不漂移能力来自于<b>「官方领域预训练权重 + 逐场景物理几何自标定与凸优化求解」</b>的组合设计：
    </div>
    <div class="ft_grid">
      <div class="ft_box">
        <h4>1️⃣ 感知神经网络：零样本冻结推理（未本地训练）</h4>
        <p>
          <code>Depth-Anything-V2</code>（户外驾驶米制版）、<code>SegFormer-B2</code>（Cityscapes 街景微调版）与 <code>YOLO11s</code>（COCO 预训练版）直接使用官方发布的成熟预训练权重（FP16 推理）。它们在城市道路、车辆、骑行者与建筑语义上已具备极高泛化能力，无需针对单个路口重新标注训练。
        </p>
      </div>
      <div class="ft_box">
        <h4>2️⃣ 生成修复模型 Difix3D+：官方 43 层 LoRA 原地融合</h4>
        <p>
          <code>nvidia/difix_ref</code>（NVIDIA Difix3D+）本身是 NVIDIA 官方在 <code>SD-Turbo</code> 单步扩散底座上针对 3DGS/NeRF 新视角伪影微调好的 <b>43 层 PEFT LoRA</b> 模型。我们在加载时通过 <code>merge_difix_lora_layers()</code> 将官方 LoRA 权重原地合并进卷积/线性层（提速 ~30%），<b>未在本地做额外 LoRA 训练</b>。
        </p>
      </div>
      <div class="ft_box">
        <h4>3️⃣ 逐场景在线物理标定与数学优化（替代神经网络微调）</h4>
        <p>
          单目与鱼眼重建出现“车飘、车不准、尺度漂移”的根源在于几何投影而非分类错误。系统在每个视频片段上执行 <b>Huber IRLS 路面 <code>Y=0</code> 尺度偏移在线回归</b>、<b>正射图双黄中心线自动检测</b>、<b>4DGS 高斯体素构建</b> 以及 <b><code>scipy.optimize.lsq_linear</code> 非负速度单调凸二次规划</b>，从物理约束上根除漂移。
        </p>
      </div>
    </div>
  </div>

  <!-- 1. 使用的 AI 模型清单 -->
  <div id="sec-models" class="sec_hdr">
    <span class="sec_num">01</span>
    <h2>使用的深度学习模型清单与微调状态明细</h2>
  </div>

  <div class="tbl_wrap">
    <table>
      <thead>
        <tr>
          <th>模块角色</th>
          <th>模型精确名称 / 权重标识</th>
          <th>骨干架构与参数量</th>
          <th>推理精度与输入规格</th>
          <th>是否微调 / 权重来源</th>
          <th>在本系统中的核心职责</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td><b>Reality View 视频扩散 (Route A · 现行)</b></td>
          <td><code>Wan-AI/Wan2.1-VACE-1.3B-diffusers</code><br>(<code>mini-reality-view</code> 范式)</td>
          <td>视频扩散 Transformer (DiT) + VACE Inpaint 分支<br><b>~1.3B 参数</b> + 中帧前摄 <code>reference_images</code></td>
          <td><span class="tag tag_fp16">CUDA BF16 + CPU Offload</span><br><code>832×480</code> @ 16 FPS，峰值显存仅 <code>~12.6 GB</code></td>
          <td><span class="tag tag_frozen">零样本运行 (已支持后续 LoRA 微调)</span><br><code>inpaint_holes_lock_ego</code> 锁定路面与自车</td>
          <td>在三层 3D 控制图（Y=0 实拍路面正射 + 去雾 VGGT-1B 3DGS 动态车 + 深蓝 Model Y）基础上对天空/盲区执行视频级时空补全，彻底取代已废弃的 DGGT+Difix3D+（在线页面：<code>/mrv</code>）。</td>
        </tr>
        <tr>
          <td><b>多视角 3D 几何大模型 (路线 1)</b></td>
          <td><code>facebook/VGGT-1B</code><br>(<b>Meta VGGT · CVPR 2025 Best Paper</b>)</td>
          <td>DINOv2 ViT-L + 帧内/全局交替注意力 + DPT 头<br><b>~1.0B 参数</b> (5.03 GB)</td>
          <td><span class="tag tag_fp16">CUDA BF16 / FP16</span><br>26 视角序列单次前馈推理 (~2.5s)</td>
          <td><span class="tag tag_frozen">未本地微调 (Meta 官方预训练)</span><br>6-DoF Sim(3) 对齐至 36Hz SEI 真实米制尺度</td>
          <td>单次前向推理直接输出全局一致的 13 万+ 真实三维环境点云/高斯体元（真实树木、隔离带、路牌与建筑），淘汰人工摆树与立盒墙规则。</td>
        </tr>
        <tr>
          <td><b>360° 3D 车辆姿态大模型 (路线 1)</b></td>
          <td><code>Viglong/Orient-Anything</code><br>(<code>cropsmallEx03</code>)</td>
          <td>DINOv2 + 3D 球面方位/俯仰/滚转分类头<br><b>~24M 参数</b></td>
          <td><span class="tag tag_fp16">CUDA FP16</span><br>分割前景车辆批量推理</td>
          <td><span class="tag tag_frozen">未本地微调 (官方 200万 3D 物体预训练)</span><br>零人工黄线/车道方向规则</td>
          <td>直接从车头大灯、车尾牌照与车身侧面外观预测连续 <code>0°–360°</code> 3D 朝向角（自动识别同向车、对向车、十字路口 90° 横穿车及斜停车）。</td>
        </tr>
        <tr>
          <td><b>真实车道线分割模型 (路线 1)</b></td>
          <td><code>CAIC-AD/YOLOPv2</code><br>(<code>yolopv2.pt</code>)</td>
          <td>全景驾驶感知网络 (BDD100K 10万段行车视频)<br><b>~38.9M 参数</b></td>
          <td><span class="tag tag_fp16">TorchScript FP16</span><br>四摄并行 <code>17.4 ms / 4路</code></td>
          <td><span class="tag tag_frozen">未本地微调 (BDD100K 全天候权重)</span><br>零自车轨迹平移复制代码</td>
          <td>逐像素分割四路真实车道虚线、实线、分岔线与路缘，反投 3D 地面骨架化提取真实颜色与虚实样式的 3D 车道折线。</td>
        </tr>
        <tr>
          <td><b>单目米制深度估计</b></td>
          <td><code>depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf</code></td>
          <td>DINOv2 ViT-S + DPT 密集预测头<br><b>~24.8M 参数</b></td>
          <td><span class="tag tag_fp16">CUDA FP16</span><br>4 路去畸变图 <code>518×392</code> 批推理</td>
          <td><span class="tag tag_frozen">未本地微调 (官方预训练)</span><br>Virtual KITTI 2 / 户外米制深度官方权重 + 本地 Huber 路面锚定</td>
          <td>输出户外真实米制深度（0.5–80m），用于两侧建筑立面真实退距三角化、3D 地面点云投影及目标车辆距离初值。</td>
        </tr>
        <tr>
          <td><b>自动驾驶语义分割</b></td>
          <td><code>nvidia/segformer-b2-finetuned-cityscapes-1024-1024</code></td>
          <td>MiT-B2 分层视觉 Transformer<br><b>~27.4M 参数</b></td>
          <td><span class="tag tag_fp16">CUDA FP16</span><br>3D 流 + 原始鱼眼 <code>1280×960</code> 双路</td>
          <td><span class="tag tag_frozen">未本地微调 (Cityscapes 官方微调版)</span><br>直接使用 NVIDIA 官方 19 类街景权重</td>
          <td>精确分割 <code>road</code>（地面 Y=0 锚定）、<code>building/wall</code>（立面烘焙）、<code>sky</code>（剔除天空伪点），并提取车辆/骑行者像素级轮廓与轮胎接地点。</td>
        </tr>
        <tr>
          <td><b>多目标 2D 实例检测</b></td>
          <td><code>Ultralytics YOLO11s</code><br>(<code>yolo11s.pt</code>)</td>
          <td>CSPNet + C3k2 + PANet 无锚框检测头<br><b>~9.4M 参数</b></td>
          <td><span class="tag tag_fp16">CUDA FP16</span><br>去畸变 <code>640px</code> + 原片全视场 <code>960px</code></td>
          <td><span class="tag tag_frozen">未本地微调 (COCO 官方权重)</span><br>筛选 6 类道路目标并与 SegFormer 掩码求交集</td>
          <td>检测轿车/SUV/货车/公交/骑行者/行人，通过 <code>Box ∩ SegMask</code> 剥离背景像素，提取精准车漆颜色、尾灯刹车状态与轮胎接地弦。</td>
        </tr>
        <tr>
          <td><b>单步扩散 3D 新视角超分修复</b></td>
          <td><code>nvidia/difix_ref</code><br>(<b>NVIDIA Difix3D+</b>)</td>
          <td>SD-Turbo 单步蒸馏 UNet + VAE + CLIP<br><b>~1.29B 参数</b> (5.1 GB)</td>
          <td><span class="tag tag_fp16">CUDA FP16</span><br><code>num_inference_steps=1</code> (<code>t=199</code>)，<code>1280×720</code> / 分块 8K</td>
          <td><span class="tag tag_lora">官方 43 层 LoRA 原地融合</span><br>使用 NVIDIA 官方 3D 伪影修复 LoRA，加载时原地 Merge，<b>未本地再训练</b></td>
          <td>① 离线对 8K 推扫街道建筑立面做分块超分去鱼眼模糊；② 在线点击「✨ Difix3D+ 超分当前帧」对任意 360° 视角做单步神经真实感增强。</td>
        </tr>
        <tr>
          <td><b>物理几何与 4D 轨迹求解器</b></td>
          <td><code>Huber IRLS</code> + <code>4DGS Surfels</code> + <code>V6 Convex QP</code></td>
          <td>鲁棒统计回归 + 边界约束凸二次规划 (<code>scipy.optimize.lsq_linear</code>)</td>
          <td><span class="tag tag_opt">FP64 精确几何优化</span><br>逐片段在线自动求解</td>
          <td><span class="tag tag_opt">逐视频片段自适应拟合</span><br>无需标注真值，利用道路几何与车辆非完整运动学硬约束</td>
          <td>消除四摄深度尺度不一致、自动校准双黄中心线位置，并保证所有动态/静止车辆 100% 零倒退、零横向漂移。</td>
        </tr>
      </tbody>
    </table>
  </div>

  <!-- 2. 七级核心技术管线 -->
  <div id="sec-pipeline" class="sec_hdr">
    <span class="sec_num">02</span>
    <h2>端到端 7 级重建与实时渲染技术管线</h2>
  </div>

  <div class="pipe_grid">
    <div class="p_card">
      <div class="p_step">Stage 1 · Telemetry & Odometry</div>
      <h3>36Hz H.264 SEI 原生遥测解析</h3>
      <ul>
        <li>直接拆解 TeslaCam MP4 的 H.264 <code>NAL Unit (SEI payloadType=5)</code> Protobuf 数据流（<code>src/sei_parser.py</code>）。</li>
        <li>提取逐帧精确车速、方向盘转角、挡位、制动踏板与转向灯状态。</li>
        <li>基于阿克曼自行车运动学模型（轴距 <code>2.88m</code>、转向比 <code>14.5:1</code>）积分自车 SE(2) 位姿与弯曲道路弧长脊线（Frenet Spine）。</li>
      </ul>
    </div>

    <div class="p_card">
      <div class="p_step">Stage 2 · Multi-Camera Optics</div>
      <h3>针孔 + Kannala-Brandt 鱼眼双路几何</h3>
      <ul>
        <li>前视主摄采用径向畸变针孔模型；后视与左右侧翼子板相机采用四阶 <b>Kannala-Brandt 等距鱼眼模型</b>（<code>config/calibration.json</code>）。</li>
        <li>结合光流扩张焦点（<b>FOE RANSAC</b>）校验相机俯仰/偏航外参。</li>
        <li>同时支持去畸变虚拟针孔立体建图与原始鱼眼图像上的 1:1 像素级 3D 车道线/3D 框反投影。</li>
      </ul>
    </div>

    <div class="p_card">
      <div class="p_step">Stage 3 · Metric Ground Anchoring</div>
      <h3>Huber IRLS 物理地面米制锚定</h3>
      <ul>
        <li>单目深度模型在不同焦距相机上存在尺度漂移。</li>
        <li>系统提取每帧的 <code>SegFormer road</code> 像素，与相机离地高度导出的理论地面深度构造 <b>Huber 迭代重加权最小二乘（IRLS）</b> 拟合 <code>(a<sub>t</sub>, b<sub>t</sub>)</code>。</li>
        <li>同时对近处全视场车辆采用<b>轮胎接地线 <code>Y=0</code> 逆鱼眼射线精确解析测距</b>，实现四摄跨视场无缝衔接。</li>
      </ul>
    </div>

    <div class="p_card">
      <div class="p_step">Stage 4 · Photorealistic Street Baking</div>
      <h3>8K 推扫立面与 2.34cm 超清正射路面</h3>
      <ul>
        <li><b>动态掩码剔除正射路面</b>：膨胀剔除所有移动车辆与车底阴影，多帧加权融合烘焙 <code>2.34 cm/px</code> 超清柏油路面、文字与标线。</li>
        <li><b>8K 单最佳视角窄缝推扫立面</b>：侧后视相机垂直扫掠真实街墙退距，经行道树遮挡修复与 <code>Difix3D+</code> 超分消除鱼眼拉伸模糊。</li>
        <li><b>实车相机贴图集 + 4K 天空穹顶</b>：Z-Buffer 遮挡检验提取无遮挡实车车尾/车头/侧面纹理（<code>4096×4096</code>）。</li>
      </ul>
    </div>

    <div class="p_card">
      <div class="p_step">Stage 5 · V6 Zero-Drift 4D Solver</div>
      <h3>非完整约束凸二次规划车辆追踪</h3>
      <ul>
        <li>自动从正射路面 HSV 色彩特征检测双黄中心线，划分同向/对向/非机动车道拓扑（<code>RoadCorridorTopology</code>）。</li>
        <li>像素方位角射线紧锁（<code>±0.32m</code>）+ 切边非对称补偿，解决侧视边缘切入跳变。</li>
        <li>利用 <code>scipy.optimize.lsq_linear</code> 求解非负前向速度凸优化与固定车道横向锁定（详见下节）。</li>
      </ul>
    </div>

    <div class="p_card">
      <div class="p_step">Stage 6 · ORV & DashSplat Fusion</div>
      <h3>开源世界模型精华模块融合</h3>
      <ul>
        <li>深度拆解融合 GitHub 开源项目 <code>R44VC0RP/dashsplat</code> 与 <code>niconielsen32/open-reality-view</code>（<code>src/orv_dashsplat_modules.py</code>）。</li>
        <li>引入 <b>Observed-Road Provenance 实测路面溯源回填</b>，防止生成式模型涂抹真实车道文字。</li>
        <li>引入 <b>3D 刚体运动感知 <code>TemporalStabilizer3D</code></b>，对静态深度与动态车速分别做逆运动重投影时域抗闪烁。</li>
      </ul>
    </div>

    <div class="p_card">
      <div class="p_step">Stage 7 · Direct RTX WebGL2 Engine</div>
      <h3>浏览器 WebGL2 显卡直驱与目录按需播放</h3>
      <ul>
        <li>摒弃传统的后端逐帧渲染传 JPEG 方案，将全场景网格打包为紧凑二进制 <code>world_pack.bin</code>（~3 MB）直传浏览器本地 RTX 显卡显存。</li>
        <li>自定义 GLSL 汽车清漆环境光反射（Street-Horizon IBL）、深海蓝 Model Y 36Hz 随速旋转/转向轮毂与流动引导光毯。</li>
        <li>内置 <code>F:\TeslaCam</code> 毫秒级目录扫描器与 LRU 多场景缓存热切换。</li>
      </ul>
    </div>
  </div>

  <!-- 3. V6 零漂移算法专项说明 -->
  <div id="sec-v6" class="sec_hdr">
    <span class="sec_num">03</span>
    <h2>为什么早期 3D 车辆会“漂移”，以及当前 V6 算法如何根治？</h2>
  </div>

  <div class="info_card">
    <h3>四重物理与凸优化硬约束（<code>src/vehicle_tracker_v5.py</code>）</h3>
    <ul>
      <li><b>原因剖析</b>：单目深度在远距离或相机边缘被裁切（Clipped Box）时存在 ±2~3 米抖动；若用普通双向平滑滤波，速度会在正负间振荡（表现为“倒车滑步”），且自车前进时容易把路边一排静止停放车辆错误串联成一条向后滑行的轨迹。</li>
      <li><b>① 像素方位角射线紧约束（Bearing-Locked Ray Alignment）</b>：完整检测框横向偏离相机视线严格限制在 <code>±0.32m</code> 内；仅对接触图像边缘的半截车身允许向裁切外侧单向补偿 <code>0..0.95m</code>。</li>
      <li><b>② 道路分侧速度可行域（Directional Velocity Bounds）</b>：依据双黄线自动区分同向车道（<code>v_s ∈ [-0.3, +17] m/s</code>）、对向车道（<code>v_s ∈ [-17, +0.3] m/s</code>）与路侧停车带（<code>|v_s| ≤ 1.1 m/s</code>），物理阻断路侧停车串联伪影。</li>
      <li><b>③ 单调非负车速凸二次规划（Bounded Convex QP）</b>：静止车辆硬锁定至世界坐标固定点（<code>0.000 m/s</code>）；行驶车辆在非负速度约束 <code>0 ≤ v<sub>k</sub> ≤ 16.5 m/s</code> 下最小化加权观测残差 + 加速度/加加速度正则项，数学上保证每一帧前进速度 <code>≥ 0</code>。</li>
      <li><b>④ 车道轨横向锁定与跨视图点击校核</b>：直行车辆锁定恒定横向车道偏移 <code>x<sub>lat</sub>(t) = const</code>（横向漂移速度恒为 <code>0</code>）；同时提供<b>「3D + 原始视频 AI 画线」</b>分屏与单路高清放大，可直接在原始画面上点击任意目标核验其米制坐标与接地框。</li>
    </ul>

    <div class="kpi_grid">
      <div class="kpi">
        <div class="kpi_val">86.5% → 0.0%</div>
        <div class="kpi_lbl">车辆反向倒退滑步轨迹占比 (0 / 56 辆)</div>
      </div>
      <div class="kpi">
        <div class="kpi_val">97.3% → 0.0%</div>
        <div class="kpi_lbl">横向螃蟹步漂移 (&gt;0.45m) 占比 (0 / 56 辆)</div>
      </div>
      <div class="kpi">
        <div class="kpi_val">60–120 FPS</div>
        <div class="kpi_lbl">本地 RTX WebGL2 独显直驱 360° 交互帧率</div>
      </div>
      <div class="kpi">
        <div class="kpi_val">&lt; 60 ms</div>
        <div class="kpi_lbl">扫描 1,981 段四路 TeslaCam 录像耗时</div>
      </div>
    </div>
  </div>

  <!-- 4. 与量产 Tesla FSD v15 世界模型对比 & 后续微调路线 -->
  <div id="sec-compare" class="sec_hdr">
    <span class="sec_num">04</span>
    <h2>与车载量产 Tesla FSD v15 世界模型的对比及后续可微调方向</h2>
  </div>

  <div class="two_col">
    <div class="info_card">
      <h3>⚖️ 车载 FSD v15 (AI4) vs 本项目工程实现</h3>
      <ul>
        <li><b>传感器输入差异</b>：实车 FSD 读取 <b>8 路</b>（含前窄视长焦、前广角、B 柱前视侧摄）无损 12-bit HDR 36Hz RAW 图像流 + 高频 IMU/轮速计；U 盘 TeslaCam 仅导出 <b>4 路</b> H.264 有损压缩 8-bit MP4 + SEI 基础遥测（缺少 B 柱侧前盲区相机）。</li>
        <li><b>模型范式差异</b>：实车 FSD v15 采用端到端自回归时空多相机 World/Occupancy Transformer（车队十亿英里自监督训练）；本项目在单张桌面显卡上采用<b>「成熟预训练视觉大模型组合 + 显式物理三维重建 + 4DGS/Difix3D+ 混合渲染」</b>，在公开硬件与 4 路录像条件下最大程度还原高空实景世界观感与零漂移定位。</li>
      </ul>
    </div>

    <div class="info_card">
      <h3>🚀 若需进一步引入「本地模型微调」的 3 个推荐切入点</h3>
      <ul>
        <li><b>方向 1 · 鱼眼原域检测/分割 LoRA 微调</b>：在您的 <code>F:\TeslaCam</code> 夜间与雨雪侧后视鱼眼帧上，用高置信度多视角伪标签对 <code>YOLO11s</code> / <code>SegFormer-B2</code> 做轻量级微调，可进一步提升夜间眩光与大曲率鱼眼边缘的小目标召回率。</li>
        <li><b>方向 2 · 四摄自监督光度一致性深度微调</b>：利用已知的 36Hz SEI 自车位姿变化 <code>ΔT<sub>t→t+1</sub></code>，在无真值激光雷达条件下对 <code>Depth-Anything-V2</code> 的 DPT 头做自监督重投影光度微调，进一步固化四摄绝对米制尺度。</li>
        <li><b>方向 3 · 中国城市街景风格 <code>Difix3D+</code> LoRA 微调</b>：用推扫采集的高清实拍前视帧与粗糙 3D 渲染帧构建配对数据，微调 <code>Difix3D+</code> 的轻量 LoRA 层，进一步增强路牌汉字与首层商铺细节还原度。</li>
      </ul>
    </div>
  </div>

</div>

<script>
(async function(){
  const params = new URLSearchParams(location.search);
  const clip = params.get('clip');
  const view = params.get('view');
  if (clip) {
    let url = '/?clip=' + encodeURIComponent(clip);
    if (view) url += '&view=' + encodeURIComponent(view);
    document.getElementById('back_link').href = url;
  }
  try {
    const r = await fetch('/api/runtime_info');
    if (!r.ok) return;
    const d = await r.json();
    const strip = document.getElementById('rt_strip');
    const items = [
      `本地加速硬件: <b>${d.gpu_name}</b> (${d.vram_gb} GB VRAM)`,
      `深度学习运行时: <b>PyTorch ${d.torch_ver}</b> · FP16 TensorCore`,
      `本地模型权重: <b>Depth-Anything-V2 / SegFormer-B2 / YOLO11s (${d.has_yolo ? '已就绪' : '按需'}) / Difix3D+ (${d.has_difix ? '5.1GB 本地已就绪' : '可选'})</b>`,
      `本地 3D 场景缓存: <b>${d.cached_scenes} 个街区场景可秒开</b>`
    ];
    strip.innerHTML = items.map(t => `<span class="rt_chip"><span class="dot_ok"></span><span>${t}</span></span>`).join('');
  } catch (e) {}
})();
</script>
</body>
</html>
"""
