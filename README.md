# AstroDrizzle Studio

**v1.5.2 · C++17 / Qt 6 Widgets · macOS 与 Windows x64**

AstroDrizzle Studio 用于行星、月面、太阳表面和国际空间站凌过的幸运成像。程序读取 AVI、SER 或 FITS 序列，在本机完成选帧、亚像素配准和 Drizzle 重建，支持原始 Bayer、单色和已解码 RGB 数据。桌面程序运行时无需安装 Python。

## 开始使用

- **macOS**　打开 `AstroDrizzle.app`。从源码构建请看 [macOS 构建和打包](native/README.md#macos)。
- **Windows x64**　在 [Native Windows x64](https://github.com/Fluorine7/AstroDrizzle-Studio/actions/workflows/native-windows.yml) 选择主分支上成功的构建，下载 `AstroDrizzle-native-Windows-x64`。解压其中的便携 ZIP，运行 `bin/AstroDrizzle.exe`。也可[在本机构建](native/README.md#windows-x64)。

导入素材后，确认目标模式、相机类型和 Bayer 阵型，依次执行扫描、配准和重建。月面和太阳表面模式支持多点地貌对齐与场旋校正。详细参数、预览和导出说明见[原生版手册](native/README.md)。

## v1.5.2 更新

v1.5.2 改进了大盘面行星跟踪、月面 AP 补位选帧与高倍率 Bayer 格纹检测。内存允许时，切换格纹模式可复用原始投影，保留当前预览位置和缩放。

Windows 版可以在「数据导入 → 缓存路径」选择其他磁盘上的文件夹。程序会记住选择，下次载入时生效。空间不足时可更换目录并重试，也可以关闭当前素材释放缓存。点击「恢复默认」可切回系统临时目录。macOS 仍使用系统临时目录。

## 源码与历史版本

主分支使用根目录的 [CMake 工程](CMakeLists.txt) 构建 [C++ 应用](native/src)。原生回归测试位于 [native/tests](native/tests)。

[Python v1.3.18](https://github.com/Fluorine7/AstroDrizzle-Studio/tree/archive/python) 已归档至 `archive/python` 分支，包含旧版源码、启动脚本、打包流程、测试和数值对照工具。主分支仅在 macOS 打包和生成测试素材时使用 Python。

[MIT License](LICENSE)
