# AstroDrizzle Studio 原生版

桌面程序和处理核心使用 C++17。Qt 6 Widgets 提供桌面窗口，FFmpeg 解码 AVI，OpenCV 用于矩阵、FFT 和图像处理。FITS、SER、CFA 采样与 Drizzle 内核在本仓库实现。可执行文件 `AstroDrizzle` 提供桌面入口，`astro-bench` 调用相同的处理核心。

扫描和全画幅漂移配准使用双精度实数 FFT，直接处理每对图像的实际重叠尺寸。源码包含 [PocketFFT 固定版本](https://github.com/mreineck/pocketfft/tree/2b80f5e8f323e5c5f5aa8f4f579265d9c364728d)，编译时无需另外安装 FFT 库。

## v1.5.2 使用说明

- 月面和太阳表面模式下，有纹理的 AP 优先选用局部配准成功的帧。数量不足时才从其他有效帧中补足保留比例，手动剔除的帧始终跳过。保留 100% 时仍使用全部有效帧。
- 需要补足的帧若缺少局部拟合，程序会检查附近直接拟合成功的区块。只有两个邻区的残余位移相差不到一个输入像素时，才借用它们的平均位移。补位后先检查裁切位置，再按修正后的亚像素位置评估采样覆盖。推荐比例和实际选帧共用同一张区块索引表。大网格按行查找近邻，匹配和评分时可以取消。
- 行星占搜索区域较大时，跟踪模板会向外扩展以包含背景，减少把盘面当成背景造成的误剔除。跟踪失败时会扩大搜索，重新定位快速漂移的目标。空间站模式会记录拒收原因。可选的「保留凌过细节」将清晰帧分为两组，只融合两组一致的边缘信号。
- Bayer 局部锐度评分分别测量两组绿色像素，两个对角方向权重相同。升级后需要重新配准和重建才能使用新评分。

- 月面和太阳表面模式默认选择「自动图像测算」。先测场旋，再按参考帧的位置与拍摄时间预测各 AP 的移动，利用多处地貌修正全局平移，最后拟合局部位移。原始 Bayer 采样只在 Drizzle 投影时旋转一次。
- 有效帧不足 16 帧、时间跨度不足 2 秒或自动测算失败时，自动模式跳过场旋校正。已知速率可在第 2 步前手动输入。更改消旋模式或速率后，重新配准即可更新 AP 定位。使用赤道仪且无场旋时，可选择关闭。
- 旧版导出的 FITS 不含每帧的地貌位置。处理旧数据时，请用原始素材重新配准并重建。

- 载入 FITS、SER 或 AVI 时，可按 Esc 或点击右下角「取消」停止读取，保留之前的素材和处理结果。载入时也可以直接改「目标模式」，读取会继续，完成后采用手动选择。
- 扫描中或扫描完成后切换目标，软件会自动按新模式重新扫描。自动判断参考选中的文件或目录名和首个有效帧的文件名，名称无明确提示时沿用当前模式。
- 扫描中可直接改 Bayer 阵型。扫描后换阵型会保留已提取的帧和手动剔除记录，并更新锐度评分和预览。素材信息显示当前阵型，悬停可查看文件原有标记。
- 月面模式下，GRBG 与 GBRG 互换或 RGGB 与 BGGR 互换会保留配准，可直接重新执行 Drizzle。绿色像素位置改变或月面彩色与单色互换时，从第 2 步重新配准。行星和空间站模式切换彩色与单色时会自动重新扫描。

- 在「Drizzle 重建设置 → Bayer 格纹」中，默认的「自动检测」会按倍率检查局部 R/G、B/G 条纹和绿色通道的明暗棋盘纹。1× 的目标周期为 2 像素，2× 为 4 像素，4× 为 8 像素。高倍率检测在每个区块中分层取样，覆盖奇偶行列，减少其他周期纹理造成的误判。检测跳过饱和、过暗、覆盖不足或对比过强的采样点，要求周期信号在区块内重复并在邻区出现。处理强度在区块间平滑过渡。
- 「始终抑制」会在全图运行彩纹及棋盘纹处理，可能减弱同尺度的真实纹理。「关闭抑制」保留未滤波的投影。三档均保留高斯核的红、蓝采样中心校正。滤波不改覆盖权重。日志显示本次处理了哪些格纹。
- 在桌面版切换格纹模式时，程序会尽量复用未滤波的投影，更新格纹、白平衡预览和 PSF。每次都从相同的线性数据开始，保留视图和缩放，取消后恢复之前的模式和结果。缓存预算取可用内存的四分之一，最高 768 MiB。超出预算时会提示重新执行 Drizzle。更改其他重建参数仍需重新投影。
- 月面 Bayer 输出的 FITS 头中，`DRZGMODE` 记录所选模式，`DRZCOLOR` 和 `DRZCHECK` 分别记录是否运行了彩纹、棋盘纹处理，`DRZGRID` 记录其中是否至少运行了一种，`DRZCENTR` 记录采样中心校正。
- `astro-bench` 支持 `--grid auto|on|off` 和独立的 `--no-recenter`。为复现旧对照，`--no-grid-suppression` 同时关闭抑制及中心校正，不能与 `--grid on` 或 `--grid auto` 合用。命令行可指定 `--rotation auto` 或手动角速度（度/分钟），默认关闭消旋。指定 `--recommend` 后采用自动推荐的保留比例和核宽。`timings.json` 记录生效参数、阶段耗时和区块检测统计。`detail`、`smooth_chroma` 和 `color_correction` 表示实际启用情况，对应的 `*_requested` 字段记录请求值。`alignment.json` 提供逐帧与局部补位记录，行星与空间站的选帧顺序及旋转角度直接取自投影过程。
- 「自动推荐保留比例」会在配准完成或改变倍率、输出画幅、消旋、核类型、RGB 色差校正、质量加权、有效帧后更新。立即重建会先完成待更新的推荐。手动调整比例后，本次配准会保留手动值，点击「推荐比例」可重新采用推荐。再次推荐得到相同的重建参数时，原结果仍可导出。
- 月面推荐显示抽样 AP 入选帧数的中位数，最终核参数单独显示。运行日志记录推荐时的倍率、场旋和核参数，以及实际重建的保留比例和参与帧总数。

- 窗口标题栏显示版本和版权署名。macOS 点选「AstroDrizzle Studio → 关于 AstroDrizzle Studio」，Windows 点选「帮助 → 关于 AstroDrizzle Studio」或按 F1，可查看并复制版本号和署名。
- 导出窗口会显示最终保存路径，并标明“新文件”或“将覆盖”。选择已有文件后，核对完整路径并点击“覆盖”才会替换它。导出成功后可在运行日志中查看完整路径。
- 重启后沿用上次成功导出的目录。首次导出或原目录已失效时，FITS 序列默认保存在素材文件夹的上一级，视频默认保存在视频所在目录。可以另选位置。
- 新导出的 FITS 在文件头记录软件版本 `SWVER`、目标模式 `DRZMODE`、消旋模式 `ROTMODE`、速率 `ROTRATE`（度/分钟）、中点角度偏移 `ROTOFF`（度）和月面实际 AP 边长 `APSIZE`（像素）。自动模式下速率为零时，`ROTMODE` 仍为 `AUTO`。

- 即使数值框、收起的下拉框或滑块已有焦点，滚轮和触控板也不会修改数值、选项或播放位置。可用键盘、点击或拖动调整参数，在预览图上滚动仍可缩放。
- 导入 FITS 目录时，按尺寸、位深、标度和 Bayer 阵列选择最大的兼容组。同一布局下未标阵列的文件可并入有标记的组。含 NaN、无穷大或整数 BLANK 缺失像素的帧会整帧跳过，原因写入日志。所有帧都无效时停止导入。
- 带 BSCALE 或 BZERO 物理变换的 8/16 位 FITS 优先采用正的 DATAMAX，缺省时按转换后的物理上限归一化。此前已丢失灰阶的 TIFF 需要从原始素材重新生成。
- Windows 桌面版可在「数据导入 → 缓存路径 → 选择…」设置帧缓存文件夹，例如 `D:\AstroDrizzleCache`。程序验证可写后记住路径，点击「恢复默认」可切回系统临时目录。设置从下次载入生效，不移动已打开的缓存，不改系统临时目录或导出目录。macOS 仍使用系统临时目录。
- Windows 缓存路径下方显示可用空间。开始写入磁盘缓存时显示预计占用，载入后显示当前素材的实际磁盘缓存大小。空间不足时会显示差额。若磁盘不可用或容量无法确认，程序停止写入。点「更换目录并重试」可直接重新载入同一份素材，并保留本次手选的目标模式。
- 载入新素材成功前，上一份素材仍保持打开。需要先腾出空间时，点「关闭当前素材并释放缓存」。请先导出要保留的结果。关闭操作只释放当前会话的内存和临时缓存，原始素材、导出文件和目录中的其他文件都会保留。
- 预计或实际解码缓存超过 1.2 GB 时，程序在缓存目录所在磁盘检查可用空间，写入过程中至少预留 512 MiB。FITS、AVI 和需要转换字节序的 SER 共用此设置。无需字节序转换的 SER 直接映射原文件。
- 界面和命令行的自动画幅均将裁切尺寸乘倍率，取整后向下取偶数，每边至少 64 像素。保留比例遇到正好半帧时取最近偶数，至少保留一张有效帧。“全局质量 Top N%”按整帧排序，月面每个 AP 会独立选帧，实际参与过重建的不同帧总数可能更大。
- 播放栏可在“帧号排序”和“质量排序”之间切换，帧列表跟随排序，当前帧不变。左图标出当前帧在有效帧中的质量排名，右图标出原始帧号。已剔除帧只在右图定位。播放顺序和筛选不改变叠加选帧。
- “对齐后单帧”和对比视图的单帧使用全局平移及场旋校正，预览下方显示当前校正角。“单帧原始 / 验色”保留拍摄方向。校正角使用有效帧首尾时间的中点作基准，播放速度和排序不影响角度。月面局部 AP 校正在重建时应用。
- “中性白平衡预览”在导入彩色素材后即可使用。播放时各帧共用同一组增益，对比视图两侧使用重建结果的增益。预览白平衡会应用到 PNG，线性 FITS 和 TIFF 保留原始通道数值。
- 开启消旋时，Gaussian 投影会复用每个采样点的横纵权重，保持每个输出像素的累加顺序。
- 自动消旋在更换配准或更改有效帧后重新测算。少于 16 帧、拍摄不足 2 秒或估算不可用时，自动速率为零，原因写入运行日志。手动和经纬仪公式速率各自保存，范围为 ±30°/min。
- 月面 Bayer 方核核验包含两组绿色采样点。若推荐值仍提示 AP 内区有空洞，可降低倍率或增加不同亚像素位置的帧。开启自动核推荐时，调参后立即重建也会先完成待执行的推荐。

## macOS

Apple Silicon 发布包以 macOS 14.0 Sonoma 为最低部署目标。请使用[官方 Qt 6.11.1 桌面 SDK](https://doc.qt.io/qt-6.11/macos.html) 和 Xcode 命令行工具。脚本从固定提交构建 OpenCV、oneTBB、FFmpeg 及解码依赖，并运行回归测试。打包时只保留主程序使用的 CPU 架构，逐个检查主程序、动态库和 Qt 插件的最低系统版本。任何一项超过目标都会中止打包，检查通过后才会签名并安装到 `dist/native-macOS`。

```sh
brew install cmake ninja pkgconf meson
native/cmake/build_macos_release.sh /path/to/Qt/6.11.1/macos
```

下列 Homebrew 快速构建适合本地开发。预编译依赖可能要求较新的 macOS，分发给其他用户时请使用上面的发布脚本。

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

仅在需要与 [Python v1.3.18 归档版](https://github.com/Fluorine7/AstroDrizzle-Studio/tree/archive/python) 对照时执行本节。完成上面的 macOS 构建后，在仓库根目录单独下载归档并准备虚拟环境。

```sh
git clone --depth 1 --branch archive/python https://github.com/Fluorine7/AstroDrizzle-Studio.git build/python-reference
python3 -m venv build/python-reference/.venv
build/python-reference/.venv/bin/python -m pip install -r build/python-reference/requirements.txt
```

两版均读取原始录像，按原画幅提取、配准和重建。以下示例使用 2×、Gaussian σ 0.50、两版指定相同的 AP 边长、每个 AP 保留 60%、逐帧光度归一化和 CFA 色差校正。缺少阵列标记的单通道彩色 AVI 需要在两条命令中指定相同的 `--pattern`。

```sh
build/python-reference/.venv/bin/python build/python-reference/tools/benchmark/reference.py /path/to/moon.avi build/reference --pattern GRBG --ap 64
build/native/astro-bench /path/to/moon.avi build/cpp --pattern GRBG --ap 64 --no-grid-suppression
build/python-reference/.venv/bin/python build/python-reference/tools/benchmark/compare.py build/reference build/cpp
```

可生成固定随机种子的 12 帧、3552×3552、RGGB、RAW16 SER，模拟满幅传感器的内存与计算负载。以下命令生成新的测试文件，输出目录和录像约占 2.6 GiB 磁盘空间。

```sh
build/python-reference/.venv/bin/python native/tests/full_frame_fixture.py build/full.ser
build/python-reference/.venv/bin/python build/python-reference/tools/benchmark/reference.py build/full.ser build/reference-full --ap 256
build/native/astro-bench build/full.ser build/cpp-full --ap 256 --no-grid-suppression
build/python-reference/.venv/bin/python build/python-reference/tools/benchmark/compare.py build/reference-full build/cpp-full
```

程序将读入、提取、配准、选帧、投影、权重统计及 PSF 测量计入总耗时，记录比较文件前读取进程峰值 RSS。图像显示、用户导出和测试文件写盘在计时区间之外。每个进程的 `timings.json` 记录分段耗时和内存。重复测时时可用 `--timing-only`。比较程序逐块读取线性浮点像素及权重，同时核对 AP 中心、位移、光度、RGB 校正、逐 AP 入选集合、覆盖掩模与 PSF。

原生版在自动模式下从参考帧采样月面区域，结合纹理的两个方向和噪声选择 AP 边长，实际边长显示在配准日志中。用 `--threads 1` 或 `--threads 4` 可以测量单线程和四线程的处理耗时。

加上 `--measure-fits` 会在输出目录所在磁盘导出一次线性 FITS，记录文件大小和应用完成保存的用时，再自动清理临时文件。

### macOS 本机对照结果

以下历史测试使用 Python 提交 `71488e8`，早于归档分支的最终版本。在同一台 Apple Silicon Mac 上交替运行 Python 基准和 C++ Release 版，各起三个独立进程。表中给出中位数，箭头从 Python 指向 C++。

| 月面输入 | AP 数 | 配准耗时 | 总处理耗时 | 总体加速 | 进程峰值 RSS |
|---|---:|---:|---:|---:|---:|
| 实拍 AVI，728×512，150 帧 | 330 | 3.13 → 1.13 s | 18.48 → 2.74 s | 6.75× | 223 → 169 MiB |
| 合成 RAW16 SER，3552×3552，12 帧 | 729 | 7.62 → 4.73 s | 20.45 → 8.98 s | 2.28× | 4.75 → 1.73 GiB |

两组的参考帧、各 AP 入选帧集合及逐通道覆盖掩模均一致。实拍组和合成组的局部位移单轴最大差分别为 1.18×10⁻⁵ 和 1.95×10⁻⁶ 个输入像素以内。对应的 2× 线性 RGB 输出最大绝对差分别为 4.77×10⁻⁷ 和 3.58×10⁻⁷（归一化单位），两版测得相同的 PSF 半高全宽。3552×3552 组用于评估满画幅负载，满画幅月面实拍仍待对比。
