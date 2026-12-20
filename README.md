# Tesla 3D Video — FSD v15 Reality View 4D World Model & RTX WebGL2 360° Viewer

从真实的 **TeslaCam 四路行车记录仪视频**（`front`、`back`、`left_repeater`、`right_repeater`）与内嵌 **36Hz SEI 车辆遥测数据**（车速、方向盘转角、制动、转向灯、横摆角速度）出发，端到端重建并渲染 **Tesla FSD v15 ("Reality View") 实景 3D 世界地图视频**，并支持 **60–120 FPS 浏览器 WebGL2 显卡直驱 360° 自由交互漫游**。

![RTX WebGL2 Direct-GPU 360° World Viewer](docs/assets/webgl2_rtx_viewer.png)

![360° Multi-Angle & Satellite Bird's-Eye World Reconstruction](docs/assets/orbit_360_world_showcase.jpg)

---

## 核心特性与技术路线（V4：4DGS + Difix3D+ + ORV/DashSplat 融合 + WebGL2 显卡直驱）

1. **四摄鱼眼去畸变、FOE 自标定与物理地面米制锚定 (`src/camera_rectify.py`, `src/orv_dashsplat_modules.py`)**
   - `front` 针孔 + `back` / `left_repeater` / `right_repeater` Kannala-Brandt 鱼眼精确去畸变，融合光流扩张焦点（FOE RANSAC）外参自标定与四摄路面光度增益均衡。
   - **度量深度估计**：`Depth-Anything-V2-Metric-Outdoor`（FP16）+ `SegFormer-B2-Cityscapes` 19 类语义分割。
   - **Huber IRLS 物理地面锚定**：逐帧逐相机将 `road` 像素锚定至 `Y = 0` 物理地面，消除单目窄视场前摄尺度漂移，实现四摄严格米制对齐。

2. **8K 窄缝推扫立面重烘焙 + `2.34 cm/px` 超清路面正射 + 53 车实拍贴图集 (`scripts/rebake_pushbroom_facades_v3.py`, `scripts/rebake_hd_world_and_cars.py`)**
   - **8K Single-Best-View 推扫立面 (`8192×1024`)**：利用侧后视鱼眼相机光流运动立体三角化真实街墙退距，通过三阶段窄缝推扫拼接、首层商铺补全、前景行道树遮挡修复与分块 `NVIDIA Difix3D+` 超分，消除鱼眼边缘拉伸模糊。
   - **`2.34 cm/px` 全走廊超清正射路面 (`2048×8192`, `48m × 240m`)**：完整剔除动态车流与车底阴影，高保真还原车道线、公交专用道文字、斑马线与路口标线。
   - **Z-Buffer 遮挡检验实车贴图集 (`4096×4096`) + 4K 实景天空远景穹顶**：对 333 条 4D 追踪轨迹提取无遮挡最佳视角车尾/车头/车身实拍纹理，并烘焙真实方向索引天空与远景天际线全景图（`scripts/build_orv_sky_and_calib.py`）。

3. **4D Gaussian Splatting + `NVIDIA Difix3D+` 神经精修 + 3D 运动感知时域稳定 (`src/gs4d_scene_engine.py`, `src/fsd15_renderer_4dgs.py`)**
   - 混合流形渲染管线（实景网格 + CUDA 4DGS 体素高斯光栅化 + 自定义汽车清漆 IBL 着色器 + 深海蓝 Tesla Model Y 36Hz 随速旋转/转向轮毂）。
   - **单步神经新视角修复 (`NVIDIA Difix3D+`)**：原地融合 43 层 PEFT LoRA 权重加速推理，结合 **Observed-Road Provenance 实测路面回填** 与 **3D 运动感知 `TemporalStabilizer3D`**（静态深度重投影 + 动态刚体车速反变换），显著抑制跨帧闪烁并提升路面锐度。

4. **60–120 FPS WebGL2 / Three.js 显卡直驱 360° 实时交互查看器 (`scripts/fsd15_interactive_viewer.py`)**
   - 将全场景几何缓冲（`world_pack.bin`，约 `3 MB`）、720 帧 36Hz 4D 动态目标轨迹、硬件实例化（`InstancedMesh`）行道树与共享单车、以及全部 8K/4K 贴图一次性上传至浏览器 WebGL2 独显显存（约 `200 MB VRAM`）。
   - 自定义 GLSL 汽车清漆环境反射（Street-Horizon IBL）、三平面实车相机贴图混合与流动蓝色 FSD v15 引导光毯全部在 GPU 硬件管线内实时运行，并支持任意暂停视角下的一键 **`✨ Difix3D+ 超分当前帧`** CUDA 联动精修。

---

## 目录结构

```text
tesla-3d-video/
├── config/
│   └── calibration.json                  # 四摄内外参与车辆几何标定参数
├── src/
│   ├── sei_parser.py                     # TeslaCam MP4 H.264 SEI 36Hz 车辆遥测解析与四摄帧同步
│   ├── camera_rectify.py                 # 针孔/鱼眼去畸变与虚拟针孔相机组射线投影
│   ├── real3d_mesh_reconstruct.py        # 四摄米制深度锚定、实景街区网格与 3D 车辆点云追踪重建
│   ├── gs4d_scene_engine.py              # 4D Gaussian Splatting 动静态场景构建与帧间查询
│   ├── gs4d_rasterizer.py                # PyTorch CUDA 高斯体素光栅化器
│   ├── orv_dashsplat_modules.py          # FOE 自标定、天空全景烘焙、路面溯源回填与 3D 时域稳定器
│   ├── fsd15_renderer_4dgs.py            # FSD v15 混合流形 OpenGL + 4DGS + Difix3D+ 离线高清渲染引擎
│   ├── tesla_model.py                    # 高精度深海蓝 Tesla Model Y 车身与独立转向/旋转轮毂建模
│   └── highpoly_traffic_assets.py        # 轿车/SUV/厢式货车/公交/骑行者/行人/冬槐/共享单车 3D 资产库
├── scripts/
│   ├── fsd15_interactive_viewer.py       # 60-120 FPS WebGL2 显卡直驱 360° 实时交互服务器（含 Difix3D+ 接口）
│   ├── rebake_pushbroom_facades_v3.py    # 8K 窄缝推扫街道建筑立面重烘焙 + Difix3D+ 分块超分
│   ├── rebake_hd_world_and_cars.py       # 2.34 cm/px 超清正射路面 + 4K 实车相机贴图集重烘焙
│   ├── build_orv_sky_and_calib.py        # FOE 外参校验 + 4K 实景天空远景穹顶构建
│   └── run_fsd15_4dgs_poc.py             # 1080p FSD v15 实景世界视频端到端离线合成入口
├── viewer_static/
│   └── three.min.js                      # 本地离线 Three.js WebGL2 渲染核心（零外部 CDN 依赖）
└── render_real3d_world.py                # 基础实景 3D 街区重建与多机位渲染入口
```

---

## 环境安装

推荐使用 Windows 11 / Linux + NVIDIA RTX GPU（CUDA 12.4+ / 13.0，显存 ≥ 12 GB；完整 8K 贴图烘焙 + `Difix3D+` 推荐 ≥ 16 GB VRAM）与 `ffmpeg`：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

如需启用 `NVIDIA Difix3D+` 单步神经新视角超分修复，可提前下载模型权重至本地 `models/difix_ref`：

```powershell
.\.venv\Scripts\python.exe scripts\download_difix.py
```

---

## 快速开始

### 1. 从 TeslaCam 四路录像构建 3D 实景街区与高清重烘焙资产

```powershell
# Step 1: 解析四路录像 + 36Hz SEI 遥测，构建基础米制 3D 街区与车辆轨迹
.\.venv\Scripts\python.exe render_real3d_world.py `
  --clip "F:\TeslaCam\SavedClips\2026-12-13_16-08-15\2026-12-13_16-06-46" `
  --prefix "output\real3d_city_jiaoda" `
  --start 6 --duration 20 --stride 4 --recompute `
  --out "output\tesla_real3d_city_jiaoda.mp4"

# Step 2: 构建并优化 4D Gaussian Splatting 动静态场景检查点 (`output\poc_route1_4dgs\jiaoda_4dgs_clean.npz`)
.\.venv\Scripts\python.exe scripts\run_fsd15_4dgs_poc.py --stage build_4dgs

# Step 3: 重烘焙 2.34 cm/px 超清正射路面、53 车 4K 实拍贴图集、8K 推扫立面与 4K 实景天空穹顶
.\.venv\Scripts\python.exe scripts\rebake_hd_world_and_cars.py
.\.venv\Scripts\python.exe scripts\rebake_pushbroom_facades_v3.py
.\.venv\Scripts\python.exe scripts\build_orv_sky_and_calib.py
```

### 2. 启动 60–120 FPS WebGL2 显卡直驱 360° 交互世界查看器

```powershell
.\.venv\Scripts\python.exe scripts\fsd15_interactive_viewer.py --port 8766
```

浏览器打开 **`http://127.0.0.1:8766/`**：
- **左键拖拽**：360° 零延迟自由环绕
- **滚轮**：`4m – 170m` 远近缩放（直达卫星鸟瞰视角）
- **右键 / `Shift` + 左键拖拽**：平移观察焦点
- **`空格键` / 底部时间轴**：播放/暂停与 720 帧任意时刻跳转
- **`✨ Difix3D+ 超分当前帧`**：对任意暂停的 360° 视角调用本地 RTX GPU 执行 `Difix3D+` 单步神经画质增强

### 3. 离线渲染 1080p FSD v15 实景世界视频（含 `Difix3D+` + 3D 时域稳定）

```powershell
.\.venv\Scripts\python.exe scripts\run_fsd15_4dgs_poc.py `
  --stage render_video `
  --out-pure "output\tesla_fsd15_v4_orv_dashsplat_fused.mp4" `
  --out-verified "output\tesla_fsd15_v4_orv_dashsplat_fused_verified.mp4"
```

---

## License

Released under the [MIT License](LICENSE).
