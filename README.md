# AstroDrizzle Studio

面向**行星、月球及国际空间站（ISS）高速凌过**的**未 Debayer 原始幸运成像 Drizzle 重建桌面工具**，基于 Python + NumPy + PyQt6 构建，原生支持 **Bayer Drizzle（彩色 OSC）** 与 **Mono Drizzle（黑白）** 以及 **经纬仪消场旋（Alt-Az Derotation）**。

---

## 核心特性

### 1. 原始数据导入与自适应裁切
- 直接读取 **未 Debayer 的 2D FITS 序列文件夹**（`BITPIX = 8 / 16`）与 **SER 视频**（Bayer / Mono，自动识别 `BAYERPAT` 与传感器宽高；导入文件夹时自动跳过已导出的 `AstroDrizzle_*` 成品文件）。
- 两种预设模式：
  - **行星 / 缓慢漂移**：适用于土星、木星、月面等长期追踪视频。
  - **空间站 / 高速凌过**：支持静止背景自动抠除与瞬态残影掩膜，避免过境前后的背景行星干扰配准。
- 支持 `128×128` ~ `1024×1024`、传感器短边最大正方形及自定义像素裁切。

### 2. 亚像素配准、筛片与经纬仪消场旋
- **无插值预失真的原生 Bayer / Mono 亚像素对齐**：配准收敛至亚像素级，自动过滤异常帧并提供基于锐度与通量的质量排序与手动剔除/恢复。
- **一体化经纬仪消场旋（Alt-Az Derotation）**：
  - 支持 **自动图像测算**、**手动速率** 与 **经纬仪天文公式计算（纬度 / 高度角 / 方位角）**。
  - 支持 **目标历元角度偏移（Epoch Offset）**，可直接将多段不同时刻视频在 **单次 Drizzle 投影** 内一步对齐旋转角度，避免二次旋转插值模糊。

### 3. Bayer / Mono Drizzle 重建与智能参谋
- **倍率与画幅**：支持 `1.0× / 1.5× / 2.0× / 2.5× / 3.0× / 4.0×` 超采样重建，输出画幅支持自动匹配或 `128`–`2048 px` / 自定义像素。
- **水滴核与自动推荐（`recommend_drizzle_params`）**：内置 **Gaussian 高斯核** 与 **Square 方形重叠核**；完成配准后基于保留帧真实亚像素相位分布做周期晶格覆盖仿真，自动推荐零空洞且权重变异系数（CV）最优的 `σ` 或 `pixfrac`。
- **细节保真校正**：逐帧光度归一化（抵消薄云闪烁）、可选质量加权叠加、彩色图像 RGB 大气色散自动测量与对齐。

### 4. 实时交互看图与 BXT PSF 测算
- **多种视图模式**：`Drizzle 结果`、`对齐后单帧 (配准居中检查)`（带中心十字准星）、`单帧原始 / 验色`、`对齐单帧 vs Drizzle 对比`、`权重覆盖图 (Weight Map)`，以及独立底部闪烁对比播放栏（默认跳过已剔除帧，支持 `空格` 播放/暂停、`←/→` 逐帧、`X` 键剔除/恢复）。
- **三层分级 BXT PSF 自动测算**：优先自动搜索画面孤立点源（卫星/恒星）做 2D 椭圆形高斯拟合；无点源时自动切换为非极大值抑制（NMS）双三次边缘法线采样估算，为 PixInsight BlurXTerminator (`Lunar/Planetary Mode`) 提供精准 `PSF Diameter` 参考。
- **无损线性导出**：一键导出 `32-bit 浮点线性 FITS`、`16-bit 线性 TIFF` 与拉伸预览 `PNG`。

---

## 快速使用

### Windows x64（免安装绿色版）
1. 从仓库 **Actions**（或 **Releases**）下载最新构建产物 `AstroDrizzle-win64.zip`（已内置 Python、Qt6、NumPy、Pillow 与 MSVC 运行库）。
2. 解压后双击 **`AstroDrizzle\AstroDrizzle.exe`** 即可运行，无需额外安装 Python。

### 从源码运行（macOS / Windows / Linux）
需要 **Python 3.11+**（已在 Python 3.14 / 3.12 验证）：

```bash
pip install -r requirements.txt
python main.py
```

macOS 可直接运行启动脚本：

```bash
./launch.sh
```

---

## 自行打包 Windows x64 版本

- **在 Windows x64 本机打包**：双击运行 [`build_windows.bat`](build_windows.bat)，脚本将自动创建虚拟环境并使用 [`AstroDrizzle.spec`](AstroDrizzle.spec) 生成 `dist\AstroDrizzle\AstroDrizzle.exe` 与 `dist\AstroDrizzle-win64.zip`。
- **云端自动打包（GitHub Actions）**：仓库内置 [`.github/workflows/build-windows.yml`](.github/workflows/build-windows.yml)，推送至 `main` 或打 `v*` 版本标签时会自动在微软官方 `windows-latest`（x64）环境打包、执行启动冒烟测试并产出下载包。

---

## 开源协议

本项目基于 [MIT License](LICENSE) 开源。
