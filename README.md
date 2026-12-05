# AstroDrizzle Studio

当前版本 **v1.3.2**。

面向**行星、月面/太阳及国际空间站（ISS）高速凌过**的**未 Debayer 原始幸运成像 Drizzle 重建桌面工具**，基于 Python + NumPy + PyQt6 构建，原生支持 **Bayer Drizzle（彩色 OSC）**、**Mono Drizzle（黑白）**、**月面多点 AP 局部对齐** 以及 **经纬仪消场旋（Alt-Az Derotation）**。

---

## 核心特性

### 1. 原始数据导入与三模式支持（均支持“原分辨率”）
- 直接读取 **未 Debayer 的 2D FITS 序列**（`BITPIX = 8 / 16`）和 **SER 视频**（Bayer / Mono）。SER 按实际录制约定解释像元字节序，标志 `0` 为小端、`1` 为大端，帧时间戳统一按小端读取。
- **AVI 视频**由 PyAV 解码，支持单通道灰度、原始 Bayer 和已去马赛克的 RGB。单通道 AVI 如果缺少 Bayer 排列标记，录制自彩色相机时可在界面手动选 Bayer 阵列。RGB AVI 按 G 通道配准，各颜色通道独立重建。
- 通过「打开 AVI / SER 文件」选取录像。首次选择录像时从系统「下载」目录打开。选择没有 FITS 帧但含有 AVI 或 SER 的文件夹时，软件会列出该目录中的录像。
- 三种独立目标模式，**所有模式下“裁切大小”均保留 `原分辨率 (传感器全画幅)`**（同时支持 `128×128` ~ `1024×1024`、`最大正方形` 与自定义像素）：
  1. **行星 / 缓慢漂移**：适用于土星、木星、火星等紧致盘面目标。
  2. **月面 / 太阳表面（多点地貌对齐 AP）**：专为无赤道仪大范围漂移与多区域视宁度抖动设计（默认选用 `原分辨率`）。
  3. **空间站 / 高速凌过**：支持静止背景自动抠除与瞬态残影掩膜，避免过境前后的背景行星干扰配准。

### 2. 月面多点地貌配准 & 经纬仪消场旋
- **月面连续漂移追踪与 Multi-AP 对齐**：
  - 提取阶段采用**锚帧链式 FFT 相位相关**稳健锁定大范围漂移（支持无赤道仪长距离漂移不丢靶），且不误扣照明月面为天空背景。
  - 配准阶段自动选择参考帧、合成去噪 1× 参考地形，布置 `50%` 重叠的 **AP 区块网格**（支持 `48`–`128 px` 或自动），基于积分图按局部区域独立评估每帧锐度，并对高纹理 AP 用矢量化 Gauss-Newton 逐块测量局部视宁度畸变（平滑区自动邻域插值）。
  - 重建阶段各 AP 按保留比例独立选帧。Bayer 模式在锐度接近的候选帧中优先补齐 R/B 亚像素相位，再用二维 Hann² 窗融合各 AP。
- **一体化经纬仪消场旋（Alt-Az Derotation）**：
  - 支持 **自动图像测算**、**手动速率** 与 **经纬仪天文公式计算（纬度 / 高度角 / 方位角）**，以及 **目标历元角度偏移（Epoch Offset）**，在单次 Drizzle 投影内一步抵消场旋。自动测算会在初始角度搜索触边时扩大范围，达到最终上限时提示改用手动参数。

### 3. Bayer / Mono Drizzle 重建与智能参谋
- **倍率与画幅**：支持 `1.0× / 1.5× / 2.0× / 2.5× / 3.0× / 4.0×` 超采样重建，输出画幅支持自动匹配（含矩形原画幅比例输出）或自定义。
- **水滴核与自动推荐**：Square 方核按旋转水滴与输出像素的交叠面积加权。Gaussian 在输出横、纵轴各以 ±2.5σ 截断。月面推荐使用输出画幅内受光 AP 的实际入选帧和权重。开启消旋或应用 RGB 倍率校正时，用变换后的 CFA 晶格核验 AP 内区覆盖。重建沿用同一选帧方案。
- 月面 Bayer 的 **RGB 色差校正** 使用多帧原始 CFA 区块估计 R/B 相对 G 的位移。区域分布和拟合结果支持等向倍率差时，倍率校正也在同一次稀疏投影内完成。
- **细节保真校正**包括逐帧光度归一化（抵消薄云闪烁）和可选质量加权叠加。

### 4. 实时交互看图与 BXT PSF 测算
- **多种视图模式**：`Drizzle 结果`、`对齐后单帧 (配准居中检查)`（带中心十字准星与可选 AP 网格叠加显示）、`单帧原始 / 验色`、`对齐单帧 vs Drizzle 对比`、`权重覆盖图 (Weight Map)`，以及独立底部闪烁对比播放栏（默认跳过已剔除帧，支持 `空格` 播放/暂停、`←/→` 逐帧、`X` 键剔除/恢复）。
- **BXT PSF 自动测算**：月面先确认外缘法线暗侧连到画幅边缘的背景，再按半亮度点对齐切片，对中值 ESF 做 erf 拟合并用双侧 LSF 核对。行星优先拟合孤立点源。缺少可信测量时，界面显示由像元和投影核计算的理论下限。数值以重建图像的像素为单位，可作为 PixInsight BlurXTerminator 的 `PSF Diameter` 参考。
- **无损线性导出**：一键导出 `32-bit 浮点线性 FITS`、`16-bit 线性 TIFF` 与拉伸预览 `PNG`。

---

## 快速使用

### Windows x64（免安装绿色版 — 推荐直接下载）
1. 前往仓库右侧 **[Releases](../../releases)**（或 **Actions** 构建产物）下载已发布的 **`AstroDrizzle-win64.zip`**（已内置 Python、Qt6、NumPy、Pillow 与 MSVC 运行库）。
2. 完整解压后双击 **`AstroDrizzle\AstroDrizzle.exe`** 即可运行，无需额外安装 Python。
   > 注意：不要直接下载 GitHub “Download ZIP” 源码包去运行未构建的中间产物；请务必下载 **Releases** 中的 `AstroDrizzle-win64.zip`。

### 从源码运行（macOS / Windows / Linux）
需要 **Python 3.11 – 3.14**（Windows 打包推荐 Python 3.12 x64）：

```bash
pip install -r requirements.txt
python main.py
```

macOS 的启动脚本优先使用项目内 `.venv` 的 Python。

```bash
./launch.sh
```

---

## 自行打包 Windows x64 版本

- **在 Windows x64 本机打包**（推荐安装 Python 3.12 x64）：双击运行 [`build_windows.bat`](build_windows.bat)，构建临时文件将放入 `%TEMP%\AstroDrizzle_pyi_build`，只保留干净成品于 **`dist\AstroDrizzle\AstroDrizzle.exe`** 与 **`dist\AstroDrizzle-win64.zip`**（切勿运行任何临时目录中的中间文件）。
- **云端手动打包（GitHub Actions）**：在 Actions 中选择 **Build Windows x64 Standalone**，点击 **Run workflow** 启动打包和启动测试。以 `v*` 标签为目标手动运行时，ZIP 会上传至对应的 Release。

---

## 开源协议

本项目基于 [MIT License](LICENSE) 开源。
