# Tesla 3D Video 开源生态融合增强方案（2026-12 修订版）

> **目标项目**：`e:\aiAgent\agy\tesla-3d-video`  
> **本地硬件与工具链（实机核验）**：`NVIDIA RTX PRO 4500 Blackwell (32 GB GDDR7, sm_120)` | `Windows 11` | `PyTorch 2.14.1+cu130` | `CUDA 13.3` | 本地已有 `WSL2 / Docker` 与 `web/node_modules/three@0.187.0`（暂未安装 MSVC `cl.exe` / `colmap` / `gsplat`）  
> **数据源**：`F:\TeslaCam`（4 路录像 + 36Hz SEI 遥测）  
> **修订日期**：2026-12-31（结合源码与基线量化审计修订）  
> **定位**：结合项目当前已跑通的 `VGGT-1B` / `NeuralSRender 5B` / `Cosmos-Transfer2.5-2B` / `NVIDIA Instant-NuRec` / `Difix3D+` 基座，吸收最新开源 Reality View 与 3DGS 生态工程方法，按 **实测 ROI 优先、确保每步可量化增益** 的原则分四阶段攻克 **Step D** 核心瓶颈。

---

## 一、现状与基线实测瓶颈定位

对照 [`TODO.md`](../TODO.md) Step A–D 实测结果及对 `output/hd_rebake/inurec_splats*.bin` 的直接量化审计：
- **路线 A（`NeuralSRender 5B` 神经烘焙）**：16s 片段约 `2m50s–3m32s`，高空 `h=10.6m` 俯视路面标线与立面极锐利，但几何本质仍是“平直街墙盒”。
- **路线 B（`NVIDIA Instant-NuRec` 原生 Windows 前馈真 3DGS）**：总耗时 `27–42s`、峰值显存仅 `5.88–6.92 GB`，彻底消除纸盒街墙并还原林荫树与高空龙门架，但基线审计暴露 **4 个可量化的具体瓶颈**：

| 编号 | 当前瓶颈 | 定位文件 | 源码与量化实测表现（`default_jiaoda` 基线） |
| :--- | :--- | :--- | :--- |
| **B1** | 近车走廊浮沫、未启用车身掩码与路面 `Y=0` 漂移 | `scripts/run_instant_nurec_teslacam.py` | 1) 行驶走廊（`\|lat\|<1.3m, y∈[0.14,2.6m]`）残留 **`13,785` 个浮沫（2.53%）**，`pa-multiview` 残留 `11,294` 个（2.11%）；2) 路面中位高程漂移至 **`y = +0.091m`**（3 段 `+0.073→+0.091→+0.108m`，`std=0.194m`），直接淹没 `y=0` 车轮与 `y=0.016m` 车底阴影；3) 已有 `rect_mask` 未接入输出过滤；4) `needle (s_max/s_mid) > 5` 极端拉丝高斯达 `16,952` 个 |
| **B2** | WebGL2 3DGS 排序性能与高斯数量天花板 | `scripts/fsd15_interactive_viewer.py`、`viewer_static/three.min.js` | 自写 JS 主线程 12-bit 计数排序不仅 `220ms` 节流，还每次**整包重排并上传 4 个 Float32 属性（`28.3 MB`/次）**，导致 54.5 万高斯仅 `16–30 FPS`，迫使原始 `12.47M` 高斯裁掉 95%+；本地 `viewer_static/three.min.js` 为 `r128` UMD，需平滑升级至 `r180+` ESM 才能接入 Spark |
| **B3** | 前馈单目/跨摄域差导致高空拉伸糊感 | `scripts/run_instant_nurec_teslacam.py`、`external_repos/instant-nurec/instant_nurec/pretrained.py` | 官方 `pa-multiview` 训练于 `120°` 前+前侧跨摄，而 Tesla 前摄仅 `~52°`、侧摄朝向 `±144°` 后侧；且 3 段 Chunk 直接拼接缺乏单场景光度微调，高空俯视呈涂抹感 |
| **B4** | 离线动态车 TAA 拖影、3DGS 透明遮挡与交互体验待补齐 | `src/orv_dashsplat_modules.py`、`scripts/fsd15_interactive_viewer.py` | `TemporalStabilizer3D` 默认 `alpha_mover=0.44`（离线视频旁车残影）；`Instant-NuRec` 模式下未隐藏重复的程序化假树 `treeInst`，且缺「NSR 超清路面 + 3DGS 真立体上层」融合模式、Split View 分屏与路口自动鸟瞰运镜 |

---

## 二、参考开源生态与算法思想矩阵

> 注：项目 `external_repos/` 中已有的 `dashsplat`、`instant-nurec`、`NeuralSRender`、`open-reality-view`、`reality-view-zero` 不再重复列举。下表中部分社区项目/技术复盘（如 `open-tesla-reality-view`、`realityview`）公开检索可能存在仓库更名或未公开源码情况，**按经过物理与代码验证的算法思路自研吸收，不依赖外部仓库直接 `git clone` 复用**。

| 参考来源 / 生态方向 | 核心工程思想 | 对本项目的直接价值 |
| :--- | :--- | :--- |
| **TeslaCam 专属 3DGS 预处理**（`open-tesla-reality-view` 思路） | SEI 路径走廊浮沫剪枝 `--dehaze`、多片段低方差静态车身 `egomask`、输入侧跨摄色彩归一化 `--color-norm`、精品片段可选 Rigid Rig BA | 最契合 `F:\TeslaCam` 数据源，直接攻克 **B1**（其中 COLMAP 4.0 延后至 Phase 3 可选离线模式，避免阻塞 P0） |
| **4DGS 工程正则与防闪烁实践**（`realityview` v10–v16 复盘思路） | AbsGS `absgrad` 致密化、纯 Lambertian `sh0`、抗针状高斯拉长正则（保护扁平 `s_mid/s_min` 路面面片，惩罚 `s_max/s_mid` 针状拉丝）、`0.25m` 路面补全、动态车零 TAA（`alpha_mover=0`）、`Difix3D+` 离线反哺 3D 场 | 直接指导 **B1 / B3 / B4** 与 `gsplat >= 1.5`（内置 UT/3DGUT）单场景微调 |
| **Spark + 交互式驾驶回放**（`Tech-Realm/open-revisualizer`、`@sparkjsdev/spark`） | Three.js `r180+` + Spark WebGL2 60–120 FPS 渲染 `2M–4M` 高斯（`.spz` / `PackedSplats`）；`G` 键分屏滑杆；自动转弯检测 + 天空转向箭头；射线拾取试驾 | 直接升级 WebGL2 查看器（**B2 / B4**），复用本地已有的 `three@0.187.0` |
| **车机 `apviz` 运镜与资产扩展** | 路口提前 `0–25m` 自动平滑拉升鸟瞰视角；基于 `GLTFLoader` 的可插拔自车 3D 模型清单 | 低成本提升导出与交互演示的 FSD 导演感 |
| **因果位姿重投影去噪**（`Recurrent Pose-Warped Denoising` / `MeanFlow`） | 历史生成帧按位姿 warp → 加噪 → 投影 RGB + 覆盖率掩码驱动 3–5 步条件去噪 | 保持在 **Phase 4 独立实验**，不干扰 3DGS 主线 |

---

## 三、分阶段增强实施方案（按实测 ROI 重排：Phase 1 → Phase 4）

### ~~Phase 1：Instant-NuRec 去浮沫/精准锚定 + 动态零 TAA + 混合融合模式~~ — ❌ **已实测并放弃（2026-12-31）**

> **放弃结论与实机对比复盘**：  
> 经 `交大东路`、`北辰西路`、`来广营北路` 3 场景实跑与 WebGL2 同帧对比确认：虽然量化指标上清空了行驶走廊浮沫（`14,437 → 0`）、将路面中位高程由 `+0.091m` 拉回 `-0.023m` 并清除了前景树冠白雾与旁车道棕色大浮盘，但**在 FSD v15 `h=10.6m` 高空追尾视角下，前馈直出（587K 高斯）的 3DGS 树木与街边仍呈明显的柔和油画涂抹/糊团感，整体观感不如 `NeuralSRender 5B` 干净锐利**，且浏览器帧率受限（~15 FPS）。  
> 因此**正式放弃“前馈 Instant-NuRec 去浮沫 + NSR 路面/3DGS 上层混合模式”作为主画质升级路线**（仅保留可复用的通用小工具 `scripts/build_egomask.py` 与 `src/orv_dashsplat_modules.py` 动态车零 TAA 开关）。

![同帧双路线对比：NeuralSRender 5B vs 混合融合模式（已放弃）](assets/phase1_nsr_vs_hybrid_abandoned.jpg)

![Phase 1 净化迭代前后同视角对比（清理前 vs 清理后）](assets/phase1_inurec_cleanup_compare.jpg)

<details>
<summary>已归档的 Phase 1 实施记录（供后续复盘参考）</summary>

- **涉及文件**：`scripts/run_instant_nurec_teslacam.py`、`scripts/build_egomask.py`、`src/orv_dashsplat_modules.py`、`scripts/fsd15_interactive_viewer.py`
- **实测数据（交大东路 `pa-front`）**：走廊浮沫 `14,437 → 0`，近车保险杠灰雾 `5,813 → 3`，路面高程 `+0.0906m → -0.0231m`（`std 0.194m → 0.125m`），极端针状拉丝 `6,053 → 0`，耗时 `30.7s` / `5.88 GB`；北辰西路与来广营北路同步实测趋势一致。
- **核心教训**：纯后处理清洗（去浮沫/锚定/掩码/混合裁剪）无法弥补**前馈无迭代 3DGS 在大俯角下天然的几何软糊感**；想在画质上真正超越 `NeuralSRender 5B`，不能靠后处理修补前馈点云，必须要么进入真正的**多帧光度微调 3DGS**，要么深耕 `NeuralSRender 5B` 主路线。

</details>

---

### Phase 2（方案 B — ✅ 已实测上线）：基于 `NeuralSRender 5B` 的交互与运镜体验增强

> **策略决策（2026-12-31 方案 A 实测后拍板）**：  
> 在投入 `Three.js r128 → r187` 与 Spark 前端重写前，我们先行完成了方案 A（`Phase 3 gsplat 1.5.3` 四路单场景光度精修，见下文归档）。实测证明即使经过 6000 步完整光度微调，纯 3DGS 在 FSD v15 高空追尾（`h=10.6m`）、侧向环绕（`38°`）与鸟瞰（`32m`）视角下仍远不如 `NeuralSRender 5B` 干净锐利。因此**正式放弃 Spark 3DGS 前端大改，切入方案 B 并已完成端到端落地与浏览器实机验收**：

- **已落地文件**：`scripts/fsd15_interactive_viewer.py`
- **实机验收成果**：
  1. **默认模式回归 `NeuralSRender 5B`**：启动 `http://127.0.0.1:8766/` 默认加载最清晰锐利的 `NeuralSRender 5B` 神经烘焙实景世界（`Instant-NuRec 3DGS` 退居可选对比项）。
  2. **Split View 实时分屏卷帘（`G` 键 + `🌗 分屏对比 (G)`）**：基于 Three.js WebGL2 `setScissorTest` 同屏零延迟像素级对齐双 Pass 渲染，左侧 `NeuralSRender 5B`，右侧一键切换 **`📷 原始实拍相机投影`** 或 **`⚡ Instant-NuRec 真3DGS`**，发光分割线支持自由拖拽且不抢占 360° 视角控制；同步将 `✨ Difix3D+ 超分当前帧` 弹窗升级为前后拖拽对比卷帘。
  3. **路口自动鸟瞰运镜 + 3D 空中转向箭头带（`J` 键 + `🦅 路口自动鸟瞰`）**：基于 36Hz SEI 零相位平滑前瞻 `|Δpsi|` 与转向灯，在接近大弯道/路口时自动平滑拉升俯瞰（`h=10.6m → 25.8m, az=0° → -14°`），点亮悬浮于 `Y=4.5m` 的蓝色发光流动 3D 转向箭头带与底部居中提示胶囊，用户手动拖拽即自动让权。
  4. **高动态 86.5° 城市路口实测上线**：完成 `北京·岭上路`（`3dai_2026-10-31_08-41-41_s2_d16_42cb7df369`，`2s–18s`，`ProjCheck 49/49 = 100%`，立面覆盖 `75.6% / 77.0%`）`NeuralSRender 5B` 重建，浏览器 0 控制台错误、0 HTTP 失败验收通过。

![方案 B 实机图 1：北京·岭上路 86.5° 路口自动鸟瞰 + 3D 空中转向箭头 + G 键实时分屏对比](assets/option_b_junction_lingshanglu.png)

![方案 B 实机图 2：北京·交大东路 G 键可拖拽分屏卷帘（左 NeuralSRender 5B vs 右 Instant-NuRec 3DGS）](assets/option_b_split_jiaoda.png)

---

### ~~Phase 3（方案 A）：`Instant-NuRec` 初值 + `gsplat >= 1.5` 单场景光度精修 + Spark 扩容~~ — ❌ **已实测并放弃（2026-12-31）**

> **实测结论与放弃原因（交大东路 `default_jiaoda` 同视角硬核 PK）**：  
> 已在本地 RTX PRO 4500 Blackwell (`sm_120`) 通过自建 Docker 镜像 `tesla-gsplat:cu129`（`CUDA 12.9 + PyTorch 2.9.1 + gsplat 1.5.3`）跑通完整的四路去畸变数据集导出（`412` 帧 + `SegFormer-B2` 17px 膨胀动态车掩码 + `egomask` + 理论 `Y=0` 路面深度 + `0.25m` 路面先验点）与 **6000 步光度精修**（`AbsGS absgrad` + `sh0` 纯漫反射 + 11×11 高斯核掩码 SSIM + 抗针状拉丝正则 + 跨摄色彩/外参微调，总耗时 `169.1s`，峰值显存仅 `0.46 GB`）。
> - **同视角验证集定量确实大幅提升**：4 路验证集平均 PSNR 从 `16.66 dB` 提升至 **`20.89 dB（+4.23 dB）`**（`front 18.29→20.35`、`back 20.23→25.59`、`left_repeater 14.79→20.01`、`right_repeater 13.34→17.61`），原车高（`1.4m`）前视路面标线明显更干净且动态车辆完全无残影。
> - **但在 FSD v15 全部核心高空/环绕视角下仍远不如 `NeuralSRender 5B`**：在 `h=10.6m` 默认追尾、`38°` 侧向环绕与 `32m` 鸟瞰视角中，3DGS 受限于行车记录仪三大物理硬约束——① **一维直线零垂直视差**（路边停放车后方与屋顶/树顶存在大面积盲区白洞）、② **真实林荫树冠高度 `Y=5–12m` 物理遮挡高空追尾/环绕镜头**（产生大片近镜糊团）、③ **TeslaCam SEI 缺俯仰/横滚角 IMU 导致 240m 走廊细枝与砖墙无法亚像素三角化**——整体观感远逊于 `NeuralSRender 5B`。
> - **决策**：按“确保肉眼画质优于现有基线才继续投入”的原则，**正式终止纯 3DGS + Spark 前端重写路线**，保留 `docker/Dockerfile.gsplat`、`scripts/export_gsplat_dataset.py`、`scripts/train_gsplat_poc.py` 作为技术档案，全面转向 **Phase 2（方案 B）**。

![方案 A 实测 PK：NeuralSRender 5B vs gsplat 1.5.3 6000步单场景光度微调](assets/option_a_gsplat_vs_nsr.jpg)

<details>
<summary>已归档的方案 A（gsplat 1.5.3 PoC）关键实验数据与排错记录</summary>

- **Docker 工具链**：`docker/Dockerfile.gsplat`（多阶段 `condaforge/miniforge3` + `nvidia/cuda:12.9.1-devel` + 清华源 `torch==2.9.1` & `gsplat==1.5.3`，`sm_120` CUDA 内核 JIT 缓存持久化）。
- **关键收敛调优**：定位并修复了 `lr_means` 乘大 `scene_scale` 发散、自写 7×7 盒滤波掩码 DSSIM 边界渗漏导致 `-2.3 dB` 崩溃等问题，替换为 11×11 高斯核掩码替换 SSIM 与官方 `absgrad=True` 阈值（`grow_grad2d=0.0008`）后全四路稳定单调收敛。
- **最终指标（`output/gsplat_poc_jiaoda/run_v3/summary.json`）**：初始 `621,597` 高斯 → 精修后保留 `518,369` 高斯；训练 `169.1s`；峰值显存 `0.46 GB`；`PSNR(all) 16.66 → 20.89 dB`。

</details>

---

### Phase 4（✅ 核心项已上线）：基于 `NeuralSRender 5B` 基线的深度几何防穿帮、多车型与自由试驾升级

- **已落地文件**：`src/fsd15_renderer_4dgs.py`、`src/tesla_model.py`、`scripts/fsd15_interactive_viewer.py`
- **实机验收成果**：
  1. **转弯路口立面防穿帮与开阔化**：`_build_detailed_beijing_facade_mesh` 新增平滑曲率与弧长分析，在转弯/十字路口区自动切分并退让立面街墙（前后 `±5m` 斑马线广场余量）并对缓弯内侧进深做防自交保护，彻底根治 `北京·岭上路` 86.5° 转弯内角折叠穿帮与外侧封闭弧墙，同时直道 `交大东路` 100% 无损保留。
  2. **4 款特斯拉 3D 车模 0ms 切换（`C` 键 / `🚗 车型切换`）**：新增独立硬核棱角不锈钢 **Cybertruck** 几何（含贯穿式前后灯带与越野宽胎），与 **Model Y 深海蓝 / Model 3 珍珠白 / Model S 烈焰红** 四车 0ms 实时互切并联动转向灯动态闪烁。
  3. **3D 实景自由试驾（`F` 键 / `🎮 自由试驾`）**：支持 `WASD` / 方向键阿克曼驾驶、**点击路面 Tap-to-Go**（发光信标 + 纯追踪 FSD 自动巡航 + 实时弯曲蓝色光毯）以及基于走廊中线的软边界防穿帮保护。
  4. **新场景 `铁岭·昌图服务区（101° 晴天右转 + 27 动态目标）` 上线**：`NeuralSRender 5B` 3 段烘焙产出 `5.6 cm/px` 超清紧凑正射（覆盖率 `47.8%`，`ProjCheck 49/49 = 100%`），浏览器 0 报错验证晴天右转鸟瞰（`h=25.8m, az=+14°`）与青绿空中右转箭头。

![转弯路口立面防穿帮修复前后对比（北京·岭上路 86.5° 左转）](assets/nsr_polish_junction_before_after.jpg)

![Cybertruck 不锈钢车模 + 点击路面 Tap-to-Go 自由试驾实机图（北京·交大东路）](assets/nsr_polish_cybertruck_freedrive.png)

![铁岭·昌图服务区 101° 晴天右转自动鸟瞰 + Model S 烈焰红实机图](assets/nsr_polish_changtu_models.png)

- **低优先级远期支线**：在 `src/mini_reality_view_engine.py` 独立分支探索位姿重投影加噪 + 3–5 步条件去噪 / MeanFlow 思路，不干扰 `NeuralSRender 5B` 主线。

---

## 四、模型与存储规范

- 所有新增下载或转换的 AI 模型权重（如后续新增编解码器、去噪器等）统一存放至 `G:\models\`（项目内已软链 `models -> G:\models`），并在增删模型时同步更新 `G:\models\README.md`。
