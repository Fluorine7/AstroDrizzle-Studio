# AstroDrizzle Studio 原生版

桌面程序和处理核心使用 C++17。Qt 6 Widgets 提供桌面窗口，FFmpeg 解码 AVI，OpenCV 用于矩阵、FFT 和图像处理。FITS、SER、CFA 采样与 Drizzle 内核在本仓库实现。可执行文件 `AstroDrizzle` 提供桌面入口，`astro-bench` 调用相同的处理核心。

扫描和全画幅漂移配准使用双精度实数 FFT，直接处理每对图像的实际重叠尺寸。源码包含 [PocketFFT 固定版本](https://github.com/mreineck/pocketfft/tree/2b80f5e8f323e5c5f5aa8f4f579265d9c364728d)，编译时无需另外安装 FFT 库。

## v1.3.26 使用说明

- 导出窗口会显示最终保存路径，并标明“新文件”或“将覆盖”。选择已有文件后，核对完整路径并点击“覆盖”才会替换它。导出成功后可在运行日志中查看完整路径。
- 重启后沿用上次成功导出的目录。首次导出或原目录已失效时，FITS 序列默认保存在素材文件夹的上一级，视频默认保存在视频所在目录。可以另选位置。
- 新导出的 FITS 在文件头记录软件版本 `SWVER`、目标模式 `DRZMODE`、消旋模式 `ROTMODE`、速率 `ROTRATE`（度/分钟）、中点角度偏移 `ROTOFF`（度）和月面实际 AP 边长 `APSIZE`（像素）。自动模式下速率为零时，`ROTMODE` 仍为 `AUTO`。

- 即使数值框、收起的下拉框或滑块已有焦点，滚轮和触控板也不会修改数值、选项或播放位置。可用键盘、点击或拖动调整参数，在预览图上滚动仍可缩放。
- 导入 FITS 目录时，按尺寸、位深、标度和 Bayer 阵列选择最大的兼容组。同一布局下未标阵列的文件可并入有标记的组。含 NaN、无穷大或整数 BLANK 缺失像素的帧会整帧跳过，原因写入日志。所有帧都无效时停止导入。
- 带 BSCALE 或 BZERO 物理变换的 8/16 位 FITS 优先采用正的 DATAMAX，缺省时按转换后的物理上限归一化。此前已丢失灰阶的 TIFF 需要从原始素材重新生成。
- 预计解码缓存超过 1.2 GB 时，程序检查系统临时目录的可用空间，写入过程中至少预留 512 MiB。无需字节序转换的 SER 直接映射原文件。
- 界面和命令行的自动画幅均将裁切尺寸乘倍率，取整后向下取偶数，每边至少 64 像素。保留比例遇到正好半帧时取最近偶数，至少保留一张有效帧。“全局质量 Top N%”按整帧排序，月面每个 AP 会独立选帧，实际参与过重建的不同帧总数可能更大。
- 播放栏可在“帧号排序”和“质量排序”之间切换，帧列表跟随排序，当前帧不变。左图标出当前帧在有效帧中的质量排名，右图标出原始帧号。已剔除帧只在右图定位。播放顺序和筛选不改变叠加选帧。
- “对齐后单帧”和对比视图的单帧使用全局平移及场旋校正，预览下方显示当前校正角。“单帧原始 / 验色”保留拍摄方向。校正角使用有效帧首尾时间的中点作基准，播放速度和排序不影响角度。月面局部 AP 校正在重建时应用。
- v1.3.25 修复了月面 AP 与全局消旋重复校正导致的月缘拖影。原始采样窗口继续跟随地形，投影前从局部位移中扣除已跟踪的场旋分量。此前启用消旋的月面叠图需要从原始序列重新配准、重建。
- “中性白平衡预览”在导入彩色素材后即可使用。播放时各帧共用同一组增益，对比视图两侧使用重建结果的增益。预览白平衡会应用到 PNG，线性 FITS 和 TIFF 保留原始通道数值。
- 开启消旋时，Gaussian 投影会复用每个采样点的横纵权重，保持每个输出像素的累加顺序。
- 自动消旋在更换配准或更改有效帧后重新测算。少于 16 帧、拍摄不足 2 秒或估算不可用时，自动速率为零，原因写入运行日志。手动和经纬仪公式速率各自保存，范围为 ±30°/min。
- 月面 Bayer 方核核验包含两组绿色采样点。若推荐值仍提示 AP 内区有空洞，可降低倍率或增加不同亚像素位置的帧。开启自动核推荐时，调参后立即重建也会先完成待执行的推荐。

## macOS

本机发布包使用官方 Qt 6.11.1 桌面 SDK、OpenCV 计算模块和用于本地 AVI 解码的 FFmpeg。安装 Xcode 命令行工具后，可用下列命令重建。脚本从固定提交构建第三方库，运行测试，通过后才将应用安装到 `dist/native-macOS`。打包时只保留与主程序匹配的 CPU 架构。

```sh
brew install cmake ninja pkgconf tbb libvpx dav1d xz
native/cmake/build_macos_release.sh /path/to/Qt/6.11.1/macos
```

在 Apple Silicon 上，这个包约 55 MB。下列 Homebrew 快速开发构建约 144 MB，因为它同时部署通用 Qt、OpenCV、FFmpeg 构建所链接的 ICU、OpenBLAS 和多种视频编码库。

需要 Xcode 命令行工具、CMake、Qt 6.5 或更高版本、OpenCV、FFmpeg 和 pkg-config。在使用 Homebrew 的 Mac 上，从仓库根目录运行以下命令。

```sh
brew install cmake ninja qtbase opencv ffmpeg pkgconf
cmake -S . -B build/native -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$(brew --prefix)"
cmake --build build/native
ctest --test-dir build/native --output-on-failure
cmake --install build/native --prefix "$PWD/dist/native-macOS"
open dist/native-macOS/AstroDrizzle.app
```

安装步骤将 Qt 平台插件及第三方动态库放进应用包，并在本地签名。Homebrew 依赖的最低 macOS 版本会影响应用兼容范围，本次运行验证使用 Apple Silicon。本地打包脚本需要 Python 3.9 或更高版本，已安装的应用独立运行。

## Windows x64

Windows CI 在 Windows Server 2022 上用 MSVC x64 构建 Release。下载 Actions 中的 `AstroDrizzle-native-Windows-x64`，解压其中的便携 ZIP，运行 `bin/AstroDrizzle.exe`。同一次运行的 `windows-ui-and-measurements` 包含 100% 和 150% 显示缩放的截图，以及 2×、2.5×、3× 满幅合成素材的耗时、峰值工作集和 FITS 导出大小。

本地构建需要 Visual Studio 2022、Qt 6 的 MSVC x64 桌面组件及 vcpkg。在开发者 PowerShell 中，将 `Qt6_DIR` 指向 Qt 的 `lib/cmake/Qt6`，将 `VCPKG_ROOT` 指向 vcpkg 安装目录，然后从仓库根目录执行以下命令。

```powershell
$ports = Get-Content native/cmake/windows-deps.txt
vcpkg install @ports --triplet x64-windows-release --overlay-triplets=native/cmake/triplets --clean-after-build
cmake -S . -B build/native-win -A x64 "-DQt6_DIR=$env:Qt6_DIR" "-DCMAKE_TOOLCHAIN_FILE=$env:VCPKG_ROOT/scripts/buildsystems/vcpkg.cmake" "-DVCPKG_TARGET_TRIPLET=x64-windows-release" "-DVCPKG_OVERLAY_TRIPLETS=$pwd/native/cmake/triplets"
cmake --build build/native-win --config Release
ctest --test-dir build/native-win -C Release --output-on-failure
cmake --install build/native-win --config Release --prefix "$pwd/dist/native-win"
```

## 对照月面实拍或合成素材

Python 基准为提交 `71488e8`，包含 v1.3.18 和满幅月面 AP 内存优化。两版均读取原始录像，按原画幅提取、配准和重建。以下示例使用 2×、Gaussian σ 0.50、两版指定相同的 AP 边长、每个 AP 保留 60%、逐帧光度归一化和 CFA 色差校正。缺少阵列标记的单通道彩色 AVI 需要在两条命令中指定相同的 `--pattern`。

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python native/tests/reference.py /path/to/moon.avi build/reference --pattern GRBG --ap 64
build/native/astro-bench /path/to/moon.avi build/cpp --pattern GRBG --ap 64
.venv/bin/python native/tests/compare.py build/reference build/cpp
```

可生成固定随机种子的 12 帧、3552×3552、RGGB、RAW16 SER，模拟满幅传感器的内存与计算负载。以下命令生成新的测试文件，输出目录和录像约占 2.6 GiB 磁盘空间。

```sh
.venv/bin/python native/tests/full_frame_fixture.py build/full.ser
.venv/bin/python native/tests/reference.py build/full.ser build/reference-full --ap 256
build/native/astro-bench build/full.ser build/cpp-full --ap 256
.venv/bin/python native/tests/compare.py build/reference-full build/cpp-full
```

程序将读入、提取、配准、选帧、投影、权重统计及 PSF 测量计入总耗时，记录比较文件前读取进程峰值 RSS。图像显示、用户导出和测试文件写盘在计时区间之外。每个进程的 `timings.json` 记录分段耗时和内存。重复测时时可用 `--timing-only`。比较程序逐块读取线性浮点像素及权重，同时核对 AP 中心、位移、光度、RGB 校正、逐 AP 入选集合、覆盖掩模与 PSF。

原生版在自动模式下从参考帧采样月面区域，结合纹理的两个方向和噪声选择 AP 边长，实际边长显示在配准日志中。用 `--threads 1` 或 `--threads 4` 可以测量单线程和四线程的处理耗时。

加上 `--measure-fits` 会在输出目录所在磁盘导出一次线性 FITS，记录文件大小和应用完成保存的用时，再自动清理临时文件。

### macOS 本机对照结果

在同一台 Apple Silicon Mac 上交替运行 Python 基准和 C++ Release 版，各起三个独立进程。表中给出中位数，箭头从 Python 指向 C++。

| 月面输入 | AP 数 | 配准耗时 | 总处理耗时 | 总体加速 | 进程峰值 RSS |
|---|---:|---:|---:|---:|---:|
| 实拍 AVI，728×512，150 帧 | 330 | 3.13 → 1.13 s | 18.48 → 2.74 s | 6.75× | 223 → 169 MiB |
| 合成 RAW16 SER，3552×3552，12 帧 | 729 | 7.62 → 4.73 s | 20.45 → 8.98 s | 2.28× | 4.75 → 1.73 GiB |

两组的参考帧、各 AP 入选帧集合及逐通道覆盖掩模均一致。实拍组和合成组的局部位移单轴最大差分别为 1.18×10⁻⁵ 和 1.95×10⁻⁶ 个输入像素以内。对应的 2× 线性 RGB 输出最大绝对差分别为 4.77×10⁻⁷ 和 3.58×10⁻⁷（归一化单位），两版测得相同的 PSF 半高全宽。3552×3552 组用于评估满画幅负载，满画幅月面实拍仍待对比。
