# Tesla FSD v15 World Model Deployment TODO

本地算力：`NVIDIA RTX PRO 4500 Blackwell (32 GB GDDR7)` | 数据源：`F:\TeslaCam`

## 方案 1：WHU-USI3DV / NeuralSRender（`Wan2.2-TI2V-5B` + 官方真实驾驶 G-Buffer 权重，零门槛免 Token）
- [x] 下载并部署 100% 开放模型权重（`models/Wan2.2-TI2V-5B`、`models/NeuralSRender`）与代码（`external_repos/NeuralSRender`）
- [x] 构建 2x SSAA 硬件 OpenGL MRT 5 通道 G-Buffer 导出器（`scripts/export_neuralsrender_gbuffers.py`）
- [x] 完成 Camera-Space vs UE5 法线坐标系与 5-Ch / 3-Ch（ZeroMat）A/B 消融评测（`scripts/eval_neuralsrender_ab.py`）
- [x] 完成北京交大东路 81 帧（5.06s @ 16fps，`832x480`）全序列实景推理与对比展示（`output/neuralsrender_poc/832x480_81f_camera/nsrender_jiaoda_81f_master_showcase.mp4`）
- [x] **接入精准车流输入**：升级 `scripts/export_neuralsrender_gbuffers.py` 默认使用 V5 精准车流（`jiaoda_4dgs_clean.npz`，84 节点），并新增 `--clip-dir` 支持任意 `output/clip_cache/3dai_*` 片段（已验证北京来广营北路 81 帧通用泛化：`nsr_v2_laiguangying_81f_out.mp4`，`dL=9.44`、`11.51 GB`、`120.2s`）
- [x] **修复对比列渲染 Bug**：改为双 Pass 单 WGL 上下文顺序渲染，`opengl_raw.mp4` 青色方块/黑背景彻底修复
- [x] **画质融合微调**：新增 `--mat-mode vehicles_only`（仅车身/Model Y 保留 Metallic/Roughness，路面/楼宇/树木/单车全部置零），交大东路 v2 实测 **Model Y 蓝色漆面 `B-R = +42.0`**（创全路线最高）、**时序帧间差 `dL = 10.43`**（进入平稳理想区间 `5–12`）、**3D Edge F1 = `0.719`**、强重绘 `r = 0.041`
- [x] **接入 Web 查看器**：新增 `src/nsr_showcase_page.py` 并在 `http://127.0.0.1:8766/nsr` 上线四标签页交互展示与横评（含 HTTP `206` MP4 拖拽播放、实时 `/api/nsr_metrics` 量化总表与顶部快捷按钮）

## Step A：NeuralSRender 5B 多视角神经重烘焙 -> 120 FPS 360° 可拖拽 WebGL2 3D 世界（FSD v15 模式）
- [x] 为 `scripts/export_neuralsrender_gbuffers.py` 新增 `--clean-static-bake`、`--hide-trees`、`--fov-override` 及精确米制 `depth_m.npy` + `hero_mask.npy` 导出
- [x] 通过 17 帧去树静态烘焙冒烟测试，并完成 4 段重叠 81 帧 `NeuralSRender 5B` 走廊重绘（共 324 帧覆盖完整 20s / 240m 交大东路，均匀阴天无硬阴影，峰值显存 `11.51 GB`）
- [x] 构建 `scripts/bake_neuralsrender_to_webgl.py` 精确逆投影融合（主车对齐验证 **`41/41 (100.0%)`**、2-Pass Huber 去幻觉均值、LAB 边距匹配），产出 `ortho_corridor_hd_nsr.png`（覆盖率 `45.3%`）、`facade_left_8k_nsr.png`（`67.3%`）、`facade_right_8k_nsr.png`（`67.3%`）、`sky_far_pano_4k_nsr.png` 与 `nsr_rebake_audit.jpg`
- [x] 接入 `http://127.0.0.1:8766/` 120 FPS WebGL2 3D 世界，新增 **`🎨 NeuralSRender 5B 神经烘焙材质`** 0ms 一键对比开关（默认开启，原相机贴图完整保留）

## Step B：通用化多片段 NeuralSRender 5B 神经烘焙流水线（支持任意 `F:\TeslaCam` 录像）
- [x] 泛化 `scripts/bake_neuralsrender_to_webgl.py`：航向无关欧氏预筛（兼容任意行驶方向/弯道）、`--clip-dir` 通用缓存目录、自适应分辨率输出（`*_nsr.png`）、晴天/阴天/黄昏/夜晚天空穹顶与雾色自适应
- [x] 新增通用一键编排器 `scripts/run_clip_neural_rebake.py`：自动检测光照匹配静态 Prompt、重叠 81 帧多段 Pass 调度、实时 `PROGRESS|<pct>|<msg>` 进度与临时 `_nsr_passes/` 自动清理
- [x] 接入 `src/teslacam_scanner.py` 与 `scripts/fsd15_interactive_viewer.py`：全局识别 `nsr_rebake_meta.json` 并展示 `🌟 神经烘焙3D` 徽章；抽屉卡片新增 **`🌟 神经烘焙3D`** 按钮、未烘焙 3D 片段新增 **`🌟 升级神经烘焙3D`** 按钮、`/api/build_clip` 支持 `mode="full_3d_nsr"` 独立子进程显存隔离执行；VGGT 片段启用神经烘焙时默认展示烘焙立面+地面网格
- [x] **第 2 个真实片段端到端验证（北京 · 来广营北路 `3dai_2026-11-21_12-30-48_s6_d14_d5ea4e85ad`）**：自动识别 `sunny_day (lum=112.7)` 并完成 3 段 243 帧重烘焙（`771.6s`，峰值显存 `11.51 GB`，投影校验 **`41/41 (100.0%)`**，左/右立面覆盖 `85.0% / 85.2%`，晴天蓝天 `fog=[0.642, 0.79, 0.92]`）；浏览器实机验证 4 张 `/tex/nsr/*` 全 `200 OK`、0 个 404/JS 错误、0ms 零请求切换
- [x] 修复 `1280px` 宽度下 `#hud` 与 `#mode_panel` 的 `10px` 顶栏重叠问题（`#hud` 固定 `width:296px`，`#mode_panel` `max-width:calc(100vw - 336px)`）
- [x] **开阔林荫道自动检测（`has_buildings` / `bldg_ratio`）**：`live_clip_engine.py` 保存每侧建筑占比，开阔道路隐藏合成墙面并保留 VGGT 点云树木

## Step C：速度 4× 提速 + 紧凑 HD 走廊正射 + 3 大高反差城市场景实测
- [x] **单会话 GPU 常驻推理（`run_neuralsrender_infer.py`）**：修复 32 GB 显卡仍走 CPU offload 的瓶颈，`Wan2.2-TI2V-5B` + `VAE` 全程常驻 GPU（峰值显存仅 **`16.66 GB`**），`--gbuf-dirs` 单会话批量推理（`38.5s/段` vs 旧 `244s/段`）
- [x] **单会话批量 G-Buffer 导出（`export_neuralsrender_gbuffers.py`）**：新增 `--batch-starts` / `--batch-tags`，跳过批量烘焙冗余 `opengl_raw.mp4` 与审计图（`45–53s` 导出全部 3 段）
- [x] **CUDA 向量化逆投影烘焙 + 紧凑 HD 走廊正射（`bake_neuralsrender_to_webgl.py`）**：烘焙耗时从 **`101.2s` → `5.8–7.3s`（13.9×–17.4× 加速）**；`nsr_ortho_bounds` 紧贴轨迹（`~10.6–14.1 cm/px`，路面覆盖率由 `5.2%` 提升至 **`35.4%–44.3%`**）；收紧立面掠射角 `cos_inc > 0.28` + 色度安全 LAB 匹配 + 轻度锐化
- [x] **端到端速度实测对比（16s 片段）**：
  - 旧流水线（`来广营北路`, `3×81f, 24步`, CPU offload + NumPy 烘焙）：**`771.6s`（`12m 52s`）**
  - 新流水线（`fast`: `3×49f@8fps, 16步`, GPU 常驻 + CUDA 烘焙）：
    - **北京 · 北辰西路（白天玻璃高楼）**：`3dai_2026-11-01_09-03-54_s26_d16_39d0c138f0` — **`170.1s`（`2m 50s`，提速 `4.5×`）**，`22` 目标，`ProjCheck 49/49`，路面 `44.3%` / 左 `76.6%` / 右 `75.4%`
    - **北京 · 蓬莱苑南街（雨天黄昏）**：`3dai_2026-11-07_16-44-56_s0_d16_884e04c3e3` — **`212.0s`（`3m 32s`，提速 `3.6×`）**，`ProjCheck 49/49`，路面 `39.9%` / 左 `79.7%` / 右 `76.2%`
    - **北京 · 太阳宫南街（霓虹夜景）**：`3dai_2026-11-22_21-16-24_s0_d16_ab4758cb8d` — **`210.2s`（`3m 30s`，提速 `3.7×`）**，`7` 目标，`ProjCheck 49/49`，路面 `35.4%` / 左 `83.5%` / 右 `83.8%`，`fog=[0.04, 0.04, 0.04]`

## 方案 2：NVIDIA Cosmos-Transfer2.5-2B（NVIDIA 官方 Physical AI Sim-to-Real 世界基座模型）
- [x] 配置 HuggingFace Token 并接受 `nvidia/Cosmos-Transfer2.5-2B` 与 `nvidia/Cosmos-Guardrail1` 协议
- [x] 通过 **ModelScope 国内 CDN（8 线程，峰值 `69.1 MB/s`）** 下载 `Cosmos-Reason1-7B` + `Cosmos-Transfer2.5-2B` 最新权重（复用本地 `Wan2.1` VAE，共 `24.76 GB`，耗时 `9m18s`），并用官方 `third_party/convert_cosmos_to_diffusers.py`（`strict=True`）转换至 `models/Cosmos-Transfer2.5-2B`
- [x] 构建多 ControlNet 融合推理脚本（`scripts/run_cosmos_transfer25_infer.py`），支持 `depth + edge + blur`、`Qwen2.5-VL-7B` 预编码卸载与全离线运行
- [x] 完成 3 轮 17 帧消融调参并跑通完整 **81 帧（5.06s @ 16fps，`832x480`，36 步）** 推理（`depth=0.25 + blur=0.75, gs=2.5`；峰值显存 **`12.02 GB`**，耗时 **`608.1s`**）

## 方案 3：双模型同片段横向对比评测（NeuralSRender 5B vs Cosmos-Transfer2.5-2B）
- [x] 固定同一套北京交大东路 81 帧 G-Buffer 输入，生成 2×2 对比视频（`output/cosmos_transfer25_poc/832x480_81f/world_model_ab_81f_compare.mp4`）与 4 列评测大图（`world_model_ab_81f_sheet.jpg`）
- [x] 完成 5 项核心维度定量+视觉并排对比（`scripts/compare_world_models_81f.py`）：
  - **写实重绘与真实感（胜出：`NeuralSRender 5B`）**：NeuralSRender 自动补齐冬日阴天天空、逼真红砖墙/车窗/光影与柏油路面（清晰度 `1011.9` / `1386.3`）；Cosmos-Transfer2.5-2B（`blur=0.75 + depth=0.25`）偏保守（与原 `BaseColor` 相关性 `r=0.843`），保留了顶部黑天空且路面带轻微纹理交叉痕
  - **色彩/几何忠实度 & 无标线幻觉（胜出：`Cosmos-Transfer2.5-2B`）**：`Lum=103.2`、`Sat=30.9` 最接近实拍前摄（`106.7` / `26.3`），完全不乱加斑马线/箭头；NeuralSRender 3-Ch 几何 Edge F1 更高（`0.745` vs `0.635`）但 5-Ch 偶发黄线幻觉
  - **显存占用**：Cosmos `12.02 GB`（含 Qwen 冷启动 `16.98 GB`）vs NeuralSRender `~17–20 GB`
- [x] **结论**：选定 **`NeuralSRender 5B (3-Ch Tuned)`** 作为当前主力第三人称写实世界渲染底座，后续优先投入完善方案 1 的 4 个待办（精准 `vehicle_tracker_v5` 车流输入、修复 `opengl_raw` 对比列、仅车身保留材质融合、接入 `http://127.0.0.1:8766` Web 查看器）

## Step D：NVIDIA Instant-NuRec 前馈真 3DGS 实测（原生 Windows + WebGL2 椭球高斯渲染）
- [x] 克隆官方 `NVIDIA/instant-nurec` 至 `external_repos/instant-nurec`，并下载 `instant_nurec_pa_front_1.1.0.pth`（`730.2 MB`）与 `instant_nurec_pa_multiview_1.1.0.pth`（`730.2 MB`）至 `models/instant-nurec/`
- [x] 构建零 Docker / 零 WSL2 原生 Windows 推理脚本 `scripts/run_instant_nurec_teslacam.py`（纯 Python `_StubFinder` 自动桩掉未用依赖，`574` 权重键完整加载 `missing=0, unexpected=0`，米制路面 `y=0m` 对齐、紧凑 32B/splat 二进制打包与 35% 路面分层裁剪）
- [x] 在 `src/teslacam_scanner.py` 与 `scripts/fsd15_interactive_viewer.py` 新增原生 WebGL2 椭球 3DGS 渲染器（EWA 2D 协方差投影 + 12-bit 计数排序 + `#tg_inurec` 与 `#tg_nsr_bake` 0ms 零请求互切）
- [x] **修复关键 WebGL2 渲染 Bug**：定位并修复 `sMat` 顶点着色器 `minor` 特征向量左手系（`det=-1` 导致 100% 实例四边形被背面剔除，0 像素输出），改为右手系 `vec2(-diagVec.y, diagVec.x)` + `side: THREE.DoubleSide`，同步设置 `skyMesh.renderOrder=-10`、排序节流（`220ms`）并隐藏冲突的 `#tg_vggt` 徽标
- [x] **3 大真实场景端到端实测（`pa-front` 前馈直出，另有交大东路 `pa-multiview` 基准）**：
  - **北京 · 交大东路（`default_jiaoda`）**：`pa-front` **`545,556` 高斯**（原始 `12.47M`，`17.46 MB`），前向 **`3.07s`** / 总耗时 **`34.4s`** / 峰值显存 **`5.88 GB`**（`pa-multiview`：`535,757` 高斯，`17.14 MB`，前向 `3.48s` / 总耗时 `42.0s` / `6.92 GB`）；浏览器实测初始 **`47–55 FPS`**、回切播放 **`20–27 FPS`**
  - **北京 · 来广营北路（`3dai_2026-11-21_12-30-48_s6_d14_d5ea4e85ad`）**：**`485,014` 高斯**（`15.52 MB`），前向 **`2.88s`** / 总耗时 **`27.0s`** / 峰值显存 **`5.88 GB`**；浏览器初始 **`55 FPS`**、环绕 **`23–30 FPS`**
  - **北京 · 北辰西路（`3dai_2026-11-01_09-03-54_s26_d16_39d0c138f0`）**：**`440,873` 高斯**（`14.11 MB`），前向 **`2.92s`** / 总耗时 **`27.5s`** / 峰值显存 **`5.88 GB`**；浏览器初始 **`55 FPS`**、贴地拖拽环绕 **`16–24 FPS`**（清晰还原蓝色高空龙门架）
- [x] **诚实横向结论（`Instant-NuRec` 前馈直出 vs `NeuralSRender 5B` 神经烘焙）**：
  - **速度与显存（`Instant-NuRec` 完胜）**：总耗时 **`27.0–42.0s`** vs `170.1–212.0s`（**快 `~5–7×`**），峰值显存 **`5.88–6.92 GB`** vs `16.66 GB`（**省 `~2.4–2.8×`**）
  - **真实 3D 几何（`Instant-NuRec` 完胜）**：完全消除平直街墙“纸盒隧道”，真正还原开阔林荫道、树木层次与高空蓝色龙门架，在接近自车高度（`h=2.5m`）具备真实三维视差
  - **FSD v15 高空俯视锐利度（`NeuralSRender 5B` 完胜）**：前馈单目 `pa-front` 零迭代直出 + `12.47M→546K` 强裁剪在高空 `h=10.6m` 俯视下呈柔和/拉伸油画涂抹感，且近车地面/空气浮沫会轻微遮雾主车下包围与轮胎；`NeuralSRender 5B` 路面标线、箭头、红砖立面锐利干净得多
- [ ] **推荐下一步**：
  1. 以 `Instant-NuRec`（优先多视角 `pa-multiview`）作为初始点云，接入 **`3DGUT` 单场景光度微调（去除浮沫并大幅提升高空锐利度）+ `Difix3D+` 单步神经修复**；
  2. 或在浏览器端将 WebGL2 排序移至 Web Worker + 提高路面高斯保留/减少拉伸，同时保留 `#tg_nsr_bake` 供高空俯视清晰度对比。

## Step E：开源生态融合增强（四阶段 ROI 重排：去浮沫锚定/混合模式 → Spark 60FPS → gsplat/3DGUT 精修 → 扩展探索）
> 完整技术评估与修订方案见 [`docs/enhancement_roadmap_2026_12.md`](docs/enhancement_roadmap_2026_12.md)（已结合本地源码审计与 `RTX PRO 4500 sm_120` 实机工具链核验）。

### ~~Phase 1：Instant-NuRec 去浮沫/精准锚定 + 动态零 TAA + 混合融合模式~~ — ❌ **已实测并放弃（未超越 NeuralSRender 5B 观感）**
> 对比截图已存档：[`docs/assets/phase1_nsr_vs_hybrid_abandoned.jpg`](docs/assets/phase1_nsr_vs_hybrid_abandoned.jpg)（同帧 `NeuralSRender 5B` vs 混合模式）与 [`docs/assets/phase1_inurec_cleanup_compare.jpg`](docs/assets/phase1_inurec_cleanup_compare.jpg)（清理前后）。
> 结论：虽然 3 场景（交大东路/北辰西路/来广营北路）定量去除了走廊浮沫与路面 `+9–19cm` 上浮漂移，但在 `h=10.6m` 俯视下，前馈直出 3DGS 的树冠与街边仍显柔和糊团、观感未超越 `NeuralSRender 5B`，**放弃该主路线**（仅保留可复用基础组件 `scripts/build_egomask.py` 与 `src/orv_dashsplat_modules.py` 动态零 TAA）。
- [x] ~~Phase 1 实测与归档~~：已完成 `交大东路 / 北辰西路 / 来广营北路` 对比验证并确认放弃前馈 3DGS 混合路线（详情见 [`docs/enhancement_roadmap_2026_12.md`](docs/enhancement_roadmap_2026_12.md)）

### Phase 2（方案 B — 已完成上线）：回归 `NeuralSRender 5B` 默认 + 实时分屏卷帘与路口自动鸟瞰运镜
> 实机效果截图已存档：[`docs/assets/option_b_split_jiaoda.png`](docs/assets/option_b_split_jiaoda.png)（交大东路 `NeuralSRender 5B` vs `Instant-NuRec 3DGS` 拖拽分屏）与 [`docs/assets/option_b_junction_lingshanglu.png`](docs/assets/option_b_junction_lingshanglu.png)（北京·岭上路 86.5° 路口自动鸟瞰 + 空中转向箭头 + `G` 键实时分屏）。
- [x] **恢复查看器默认渲染为 `🎨 NeuralSRender 5B`**：有神经烘焙资产时默认启用 `NeuralSRender 5B`（3DGS 保留为可选对比项）
- [x] **Split View 实时分屏卷帘（`G` 键 + 顶部开关 `🌗 分屏对比 (G)`）**：基于 WebGL2 `setScissorTest` 同屏像素级对齐可拖拽对比 **`NeuralSRender 5B`** vs **`原始实拍相机投影` / `Instant-NuRec 3DGS`**，同步升级 `✨ Difix3D+` 弹窗为可拖拽前后对比卷帘
- [x] **路口自动鸟瞰运镜 + 空中悬浮转向箭头（`J` 键 + `🦅 路口自动鸟瞰`）**：基于 36Hz SEI 未来 `0.8–4.8s` 零相位平滑前瞻 `|Δpsi|` 与左右转向灯，平滑拉升视角（`h=10.6m→25.8m, az=0°→-14°`）并点亮 `Y=4.5m` 蓝色发光 3D 空中转向箭头带及底部提示胶囊，手动拖拽自动让权
- [x] **高动态大转弯真实素材 `NeuralSRender 5B` 重建与实测**：完成 `北京·岭上路`（`3dai_2026-10-31_08-41-41_s2_d16_42cb7df369`，`86.5°` 城市路口左转，`ProjCheck 49/49 = 100%`，左/右立面 `75.6% / 77.0%`）并在浏览器 0 报错验证上线

### ~~Phase 3（方案 A）：`gsplat >= 1.5` 单场景光度精修 + Spark 3DGS 前端重写~~ — ❌ **已实测并放弃（未超越 NeuralSRender 5B 观感）**
> 对比截图已存档：[`docs/assets/option_a_gsplat_vs_nsr.jpg`](docs/assets/option_a_gsplat_vs_nsr.jpg)（同视角 `NeuralSRender 5B` vs `gsplat 1.5.3` Step 0 / Step 6000 在 `h=10.6m / h=3.8m / 38°环绕 / 32m鸟瞰 / 前视GT验证集` 全维度对比）。
> 结论：已通过本地 Blackwell `sm_120` Docker 镜像 `tesla-gsplat:cu129` 完成四路 `6000` 步光度微调（`169.1s`，`0.46 GB` 显存，验证集 PSNR `16.66 → 20.89 dB (+4.23 dB)`），车高视角标线变清晰；但在 `h=10.6m` 追尾、`38°` 环绕与 `32m` 鸟瞰视角下，受行车记录仪零垂直视差、真实树冠遮挡高空镜头与 SEI 无俯仰 IMU 限制，仍远逊于 `NeuralSRender 5B`。按“效果确认增强才继续投入”原则正式放弃纯 3DGS 与 Spark 重写路线，直接切入方案 B。
- [x] ~~方案 A 实测与归档~~：已完成 `tesla-gsplat:cu129` 构建、`export_gsplat_dataset.py`、`train_gsplat_poc.py` 6000 步实测及同视角 PK 存档（详情见 [`docs/enhancement_roadmap_2026_12.md`](docs/enhancement_roadmap_2026_12.md)）

### Phase 4：基于 `NeuralSRender 5B` 基线的深度打磨与交互升级（✅ 核心项已完成上线）
> 实机对比与验收截图已存档：[`docs/assets/nsr_polish_junction_before_after.jpg`](docs/assets/nsr_polish_junction_before_after.jpg)（86.5° 路口防穿帮修复前后）、[`docs/assets/nsr_polish_cybertruck_freedrive.png`](docs/assets/nsr_polish_cybertruck_freedrive.png)（Cybertruck + Tap-to-Go 自由试驾）与 [`docs/assets/nsr_polish_changtu_models.png`](docs/assets/nsr_polish_changtu_models.png)（铁岭·昌图服务区 101° 大弯 + Model S 烈焰红）。
- [x] **弯道与开阔路口立面防穿帮修复（`src/fsd15_renderer_4dgs.py`）**：基于走廊弧长与平滑曲率自动识别高曲率转弯路口（`18m` 航向变化 `≥ 12°` 或内弯半径过小，前后外扩 `±5m` 斑马线广场余量），自动切分并退让立面街墙且对缓弯内侧进深做防自交钳位；`北京·岭上路` 86.5° 路口实测彻底消除内角折叠穿帮与外侧封闭弧墙，直道 `交大东路` 100% 零回退
- [x] **4 款特斯拉 3D 车模 0ms 实时切换（`src/tesla_model.py` + 查看器 `C` 键 / `🚗 车型切换`）**：新增独立棱角拉丝不锈钢 **Cybertruck**（平面法线 + 贯穿式前/后灯带 + 越野宽胎）及 **Model Y 深海蓝 / Model 3 珍珠白 / Model S 烈焰红** 四款车型 0ms 切换，同步支持 36Hz 转向灯动态闪烁
- [x] **3D 实景街区自由试驾（查看器 `F` 键 / `🎮 自由试驾`）**：完整阿克曼车辆运动学（`WASD` / 方向键加速、刹车亮尾灯、倒车、前轮联动转向）+ **点击路面 Tap-to-Go 自动导航**（发光地面信标 + 纯追踪自动转向 + 实时弯曲蓝色 FSD 光毯）+ **走廊软边界防穿帮保护**（自动限制横向偏移与起终点，永不穿墙或驶入虚空）
- [x] **高动态新场景实测上线 — 铁岭·昌图服务区（101° 晴天大弯，27 动态目标）**：`3dai_2026-10-02_12-42-00_s10_d16_83d01e6e94` 完成 `NeuralSRender 5B` 3 段烘焙（`5.6 cm/px` 超清紧凑正射覆盖率 `47.8%`，`ProjCheck 49/49 = 100%`，蓝天晴日雾色），浏览器 0 报错验证右转鸟瞰（`h=25.8m, az=+14°`）与青绿空中右转箭头
- [x] **交互式 2D / 2.5D 地图模型与地图选片（`viewer_static/dashcam_map.js` + `src/teslacam_scanner.py` + 查看器 `M` 键 / `🗺️ 地图选片`）**：解析 `event.json` 的 GCJ-02 地理坐标，接入 `/api/map_tile` 本地缓存瓦片代理（暗黑导航 / 卫星实景+路网标注 / 标准街道），支持 2.5D 倾斜立体视角、智能聚合簇与同点多录像堆叠列表、跨城行程连线、缩略图预览及一键秒开 / 神经烘焙 3D 场景
- [ ] **历史帧位姿重投影加噪 + 3–5 步条件去噪实验（低优先级独立支线）**：在 `src/mini_reality_view_engine.py` 独立分支验证低延迟因果生成链路
