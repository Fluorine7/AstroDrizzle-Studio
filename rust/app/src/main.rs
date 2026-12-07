use std::path::PathBuf;

use eframe::egui;

fn main() -> eframe::Result {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("AstroDrizzle Studio")
            .with_inner_size([1440.0, 900.0])
            .with_min_inner_size([1100.0, 720.0]),
        renderer: eframe::Renderer::Glow,
        ..Default::default()
    };
    eframe::run_native(
        "AstroDrizzle Studio",
        options,
        Box::new(|creation_context| Ok(Box::new(AstroDrizzleApp::new(creation_context)))),
    )
}

struct AstroDrizzleApp {
    target_mode: TargetMode,
    camera_mode: CameraMode,
    bayer_pattern: &'static str,
    crop_size: CropSize,
    keep_pct: u8,
    auto_keep: bool,
    scale: f32,
    kernel: DrizzleKernel,
    kernel_parameter: f32,
    auto_kernel: bool,
    flux_normalize: bool,
    quality_weights: bool,
    rgb_align: bool,
    status: String,
}

impl AstroDrizzleApp {
    fn new(creation_context: &eframe::CreationContext<'_>) -> Self {
        apply_theme(&creation_context.egui_ctx);
        install_chinese_font(&creation_context.egui_ctx);
        Self {
            target_mode: TargetMode::Planet,
            camera_mode: CameraMode::ColorBayer,
            bayer_pattern: "GBRG",
            crop_size: CropSize::Fixed(128),
            keep_pct: 50,
            auto_keep: true,
            scale: 2.0,
            kernel: DrizzleKernel::Gaussian,
            kernel_parameter: 0.35,
            auto_kernel: true,
            flux_normalize: true,
            quality_weights: false,
            rgb_align: true,
            status: format!("就绪 · core-rs {}", core_rs::VERSION),
        }
    }

    fn left_sidebar(&mut self, parent: &mut egui::Ui) {
        egui::Panel::left("processing_sidebar")
            .resizable(false)
            .default_size(394.0)
            .size_range(360.0..=500.0)
            .show(parent, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    group(ui, "1. 数据导入与提取", |ui| {
                        ui.horizontal(|ui| {
                            if ui.button("打开 AVI / SER 文件").clicked() {
                                self.status = "文件选择将在 Wave 7 接入".to_string();
                            }
                            if ui.button("打开 FITS 文件夹").clicked() {
                                self.status = "文件选择将在 Wave 7 接入".to_string();
                            }
                        });
                        ui.label(egui::RichText::new("未加载数据").color(theme::HINT));
                        form_row(ui, "目标模式:", |ui| {
                            egui::ComboBox::from_id_salt("target_mode")
                                .selected_text(self.target_mode.label())
                                .width(ui.available_width())
                                .show_ui(ui, |ui| {
                                    for mode in TargetMode::ALL {
                                        ui.selectable_value(
                                            &mut self.target_mode,
                                            mode,
                                            mode.label(),
                                        );
                                    }
                                });
                        });
                        form_row(ui, "相机类型:", |ui| {
                            egui::ComboBox::from_id_salt("camera_mode")
                                .selected_text(self.camera_mode.label())
                                .width(ui.available_width())
                                .show_ui(ui, |ui| {
                                    ui.selectable_value(
                                        &mut self.camera_mode,
                                        CameraMode::ColorBayer,
                                        CameraMode::ColorBayer.label(),
                                    );
                                    ui.selectable_value(
                                        &mut self.camera_mode,
                                        CameraMode::Mono,
                                        CameraMode::Mono.label(),
                                    );
                                });
                        });
                        form_row(ui, "拜耳阵列:", |ui| {
                            egui::ComboBox::from_id_salt("bayer_pattern")
                                .selected_text(self.bayer_pattern)
                                .width(ui.available_width())
                                .show_ui(ui, |ui| {
                                    for pattern in ["GBRG", "RGGB", "GRBG", "BGGR"] {
                                        ui.selectable_value(
                                            &mut self.bayer_pattern,
                                            pattern,
                                            pattern,
                                        );
                                    }
                                });
                        });
                        form_row(ui, "裁切大小:", |ui| {
                            egui::ComboBox::from_id_salt("crop_size")
                                .selected_text(self.crop_size.label())
                                .width(ui.available_width())
                                .show_ui(ui, |ui| {
                                    for crop in CropSize::OPTIONS {
                                        ui.selectable_value(
                                            &mut self.crop_size,
                                            crop,
                                            crop.label(),
                                        );
                                    }
                                });
                        });
                        let _ = ui.add_enabled(
                            false,
                            egui::Button::new("1. 扫描并提取帧")
                                .min_size(egui::vec2(ui.available_width(), 24.0)),
                        );
                    });

                    group(ui, "2. 配准、筛片与消场旋", |ui| {
                        let _ = ui.add_enabled(
                            false,
                            egui::Button::new("2. 亚像素配准与质量评分")
                                .min_size(egui::vec2(ui.available_width(), 24.0)),
                        );
                        ui.horizontal(|ui| {
                            ui.label("保留比例:");
                            ui.add(
                                egui::Slider::new(&mut self.keep_pct, 5..=100).show_value(false),
                            );
                            ui.label(format!("{}% (0 帧)", self.keep_pct));
                            let _ = ui.add_enabled(false, egui::Button::new("恢复全部"));
                        });
                        ui.checkbox(&mut self.auto_keep, "配准后自动推荐保留比例");
                        ui.label(
                            egui::RichText::new(
                                "提示：完成配准后将综合质量曲线与核大小推荐保留比例。",
                            )
                            .small()
                            .color(theme::HINT),
                        );
                        form_row(ui, "消旋模式:", |ui| {
                            let _ = egui::ComboBox::from_id_salt("derotation_mode")
                                .selected_text("关闭 (赤道仪 / 短时凌过)")
                                .width(ui.available_width())
                                .show_ui(ui, |_| {});
                        });
                    });

                    group(ui, "3. Drizzle 重建与导出", |ui| {
                        form_row(ui, "放大倍率:", |ui| {
                            egui::ComboBox::from_id_salt("scale")
                                .selected_text(format!("{:.1} ×", self.scale))
                                .width(ui.available_width())
                                .show_ui(ui, |ui| {
                                    for scale in [1.0, 1.5, 2.0, 2.5, 3.0, 4.0] {
                                        ui.selectable_value(
                                            &mut self.scale,
                                            scale,
                                            format!("{scale:.1} ×"),
                                        );
                                    }
                                });
                        });
                        form_row(ui, "输出画幅:", |ui| {
                            let _ = egui::ComboBox::from_id_salt("output_size")
                                .selected_text("自动匹配 (裁切×倍率)")
                                .width(ui.available_width())
                                .show_ui(ui, |_| {});
                        });
                        form_row(ui, "水滴核类型:", |ui| {
                            egui::ComboBox::from_id_salt("kernel")
                                .selected_text(self.kernel.label())
                                .width(ui.available_width())
                                .show_ui(ui, |ui| {
                                    ui.selectable_value(
                                        &mut self.kernel,
                                        DrizzleKernel::Gaussian,
                                        DrizzleKernel::Gaussian.label(),
                                    );
                                    ui.selectable_value(
                                        &mut self.kernel,
                                        DrizzleKernel::Square,
                                        DrizzleKernel::Square.label(),
                                    );
                                });
                        });
                        form_row(ui, "核半径 σ:", |ui| {
                            ui.add(
                                egui::DragValue::new(&mut self.kernel_parameter)
                                    .range(0.15..=1.5)
                                    .speed(0.05)
                                    .fixed_decimals(2),
                            );
                            let _ = ui.add_enabled(false, egui::Button::new("自动推荐"));
                        });
                        ui.checkbox(&mut self.auto_kernel, "配准/调参后自动推荐核参数");
                        ui.checkbox(&mut self.flux_normalize, "逐帧光度归一化 (消除薄云闪烁)");
                        ui.checkbox(&mut self.quality_weights, "质量加权叠加");
                        ui.checkbox(&mut self.rgb_align, "自动校正 RGB 色差");
                        let _ = ui.add_enabled(
                            false,
                            egui::Button::new("3. 执行 Drizzle 重建")
                                .min_size(egui::vec2(ui.available_width(), 28.0)),
                        );
                        let _ = ui.add_enabled(
                            false,
                            egui::Button::new("导出结果文件...")
                                .min_size(egui::vec2(ui.available_width(), 26.0)),
                        );
                    });
                    ui.add_space(8.0);
                });
            });
    }

    fn central_workspace(&mut self, parent: &mut egui::Ui) {
        egui::CentralPanel::default()
            .frame(egui::Frame::NONE.fill(theme::BACKGROUND))
            .show(parent, |ui| {
                ui.horizontal(|ui| {
                    ui.label("视图:");
                    let _ = egui::ComboBox::from_id_salt("view_mode")
                        .selected_text("Drizzle 结果")
                        .width(180.0)
                        .show_ui(ui, |_| {});
                    ui.label("拉伸:");
                    let _ = egui::ComboBox::from_id_salt("stretch")
                        .selected_text("Gamma (0.55)")
                        .width(180.0)
                        .show_ui(ui, |_| {});
                    let mut balanced = true;
                    ui.checkbox(&mut balanced, "中性白平衡预览");
                    let _ = ui.button("适应");
                    let _ = ui.button("1:1");
                    let _ = ui.button("4×");
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let _ = ui.add(
                            egui::Button::new(egui::RichText::new("BXT PSF 推荐: -").strong())
                                .fill(theme::GOLD_DARK),
                        );
                    });
                });

                let viewer_height = (ui.available_height() * 0.61).max(280.0);
                let (viewer_rect, _) =
                    ui.allocate_exact_size(egui::vec2(ui.available_width(), viewer_height), egui::Sense::hover());
                ui.painter()
                    .rect_filled(viewer_rect, egui::CornerRadius::same(2), theme::VIEWPORT);
                ui.painter().text(
                    viewer_rect.center(),
                    egui::Align2::CENTER_CENTER,
                    "请点击左上角导入 FITS 文件夹或 SER 视频文件",
                    egui::FontId::proportional(14.0),
                    theme::HINT,
                );

                ui.add_space(6.0);
                egui::Frame::NONE
                    .fill(theme::PANEL)
                    .inner_margin(egui::Margin::symmetric(8, 4))
                    .corner_radius(egui::CornerRadius::same(4))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.label(
                                egui::RichText::new("缩放: 100% | 滚轮缩放，拖拽平移，双击适应窗口")
                                    .color(theme::SECONDARY_TEXT),
                            );
                        });
                    });
                ui.add_space(5.0);
                egui::Frame::NONE
                    .fill(theme::PANEL)
                    .inner_margin(egui::Margin::symmetric(8, 5))
                    .corner_radius(egui::CornerRadius::same(4))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            let _ = ui.add_enabled(false, egui::Button::new("播放"));
                            let _ = ui.add_enabled(false, egui::Button::new("←"));
                            let _ = ui.add_enabled(false, egui::Button::new("→"));
                            let _ = egui::ComboBox::from_id_salt("playback_fps")
                                .selected_text("10 fps")
                                .width(96.0)
                                .show_ui(ui, |_| {});
                            let _ = egui::ComboBox::from_id_salt("playback_filter")
                                .selected_text("仅有效帧 (跳过剔除)")
                                .width(180.0)
                                .show_ui(ui, |_| {});
                            ui.add(
                                egui::Slider::new(&mut self.keep_pct, 0..=100)
                                    .show_value(false),
                            );
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    let _ = ui.add_enabled(false, egui::Button::new("剔除当前帧"));
                                    ui.label(
                                        egui::RichText::new("未提取帧")
                                            .color(theme::SECONDARY_TEXT),
                                    );
                                },
                            );
                        });
                    });
                ui.add_space(5.0);
                ui.horizontal(|ui| {
                    let _ = ui.selectable_label(
                        true,
                        egui::RichText::new("质量与光度曲线").color(theme::GOLD),
                    );
                    let _ = ui.selectable_label(false, "帧列表与剔除");
                    let _ = ui.selectable_label(false, "运行日志");
                });
                egui::Frame::NONE
                    .fill(theme::VIEWPORT)
                    .inner_margin(egui::Margin::same(12))
                    .show(ui, |ui| {
                        let height = ui.available_height().max(120.0);
                        let (rect, _) = ui.allocate_exact_size(
                            egui::vec2(ui.available_width(), height),
                            egui::Sense::hover(),
                        );
                        ui.painter().text(
                            rect.center(),
                            egui::Align2::CENTER_CENTER,
                            "完成“1. 扫描并提取帧”或“2. 亚像素配准”后将在此显示质量分布与时间轴曲线",
                            egui::FontId::proportional(13.0),
                            theme::HINT,
                        );
                    });
            });
    }
}

impl eframe::App for AstroDrizzleApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        egui::Panel::bottom("status_bar")
            .exact_size(34.0)
            .frame(
                egui::Frame::NONE
                    .fill(theme::PANEL)
                    .inner_margin(egui::Margin::symmetric(8, 4)),
            )
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label(egui::RichText::new(&self.status).color(theme::SECONDARY_TEXT));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let _ = ui.add_enabled(false, egui::Button::new("取消"));
                        ui.label("0%");
                        ui.add(
                            egui::ProgressBar::new(0.0)
                                .desired_width(250.0)
                                .show_percentage(),
                        );
                    });
                });
            });
        self.left_sidebar(ui);
        self.central_workspace(ui);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TargetMode {
    Planet,
    Lunar,
    Transit,
}

impl TargetMode {
    const ALL: [Self; 3] = [Self::Planet, Self::Lunar, Self::Transit];

    const fn label(self) -> &'static str {
        match self {
            Self::Planet => "行星 / 缓慢漂移 (土星/木星/火星)",
            Self::Lunar => "月面 / 太阳表面 (多点地貌对齐 AP)",
            Self::Transit => "空间站 / 高速凌过 (自动背景抠除)",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CameraMode {
    ColorBayer,
    Mono,
}

impl CameraMode {
    const fn label(self) -> &'static str {
        match self {
            Self::ColorBayer => "彩色 Bayer (OSC)",
            Self::Mono => "黑白 Mono",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CropSize {
    Native,
    Fixed(u16),
    MaxSquare,
    Custom,
}

impl CropSize {
    const OPTIONS: [Self; 11] = [
        Self::Native,
        Self::Fixed(128),
        Self::Fixed(256),
        Self::Fixed(384),
        Self::Fixed(512),
        Self::Fixed(640),
        Self::Fixed(768),
        Self::Fixed(896),
        Self::Fixed(1024),
        Self::MaxSquare,
        Self::Custom,
    ];

    fn label(self) -> String {
        match self {
            Self::Native => "原分辨率 (传感器全画幅)".to_string(),
            Self::Fixed(size) => format!("{size} × {size} px"),
            Self::MaxSquare => "最大正方形 (传感器短边)".to_string(),
            Self::Custom => "自定义像素...".to_string(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DrizzleKernel {
    Gaussian,
    Square,
}

impl DrizzleKernel {
    const fn label(self) -> &'static str {
        match self {
            Self::Gaussian => "Gaussian 高斯核 (平滑)",
            Self::Square => "Square 方形核 (高锐)",
        }
    }
}

fn group(ui: &mut egui::Ui, title: &str, content: impl FnOnce(&mut egui::Ui)) {
    egui::Frame::group(ui.style())
        .fill(theme::PANEL)
        .stroke(egui::Stroke::new(1.0, theme::BORDER))
        .inner_margin(egui::Margin::symmetric(9, 7))
        .corner_radius(egui::CornerRadius::same(6))
        .show(ui, |ui| {
            ui.label(egui::RichText::new(title).strong().color(theme::GOLD));
            content(ui);
        });
    ui.add_space(8.0);
}

fn form_row(ui: &mut egui::Ui, label: &str, content: impl FnOnce(&mut egui::Ui)) {
    ui.horizontal(|ui| {
        ui.set_min_height(26.0);
        ui.add_sized(
            [82.0, 22.0],
            egui::Label::new(egui::RichText::new(label).color(theme::SECONDARY_TEXT)),
        );
        ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), content);
    });
}

fn apply_theme(context: &egui::Context) {
    context.set_theme(egui::Theme::Dark);
    context.all_styles_mut(|style| {
        style.visuals = egui::Visuals::dark();
        style.visuals.panel_fill = theme::BACKGROUND;
        style.visuals.window_fill = theme::PANEL;
        style.visuals.extreme_bg_color = theme::INPUT;
        style.visuals.faint_bg_color = theme::INPUT;
        style.visuals.widgets.inactive.bg_fill = theme::BUTTON;
        style.visuals.widgets.inactive.bg_stroke = egui::Stroke::new(1.0, theme::BORDER);
        style.visuals.widgets.hovered.bg_fill = theme::BUTTON_HOVER;
        style.visuals.widgets.hovered.bg_stroke = egui::Stroke::new(1.0, theme::BORDER_ACTIVE);
        style.visuals.widgets.active.bg_fill = theme::BUTTON_PRESSED;
        style.visuals.selection.bg_fill = theme::BLUE;
        style.visuals.selection.stroke = egui::Stroke::new(1.0, theme::BLUE_LIGHT);
        style.spacing.item_spacing = egui::vec2(6.0, 6.0);
        style.spacing.button_padding = egui::vec2(10.0, 4.0);
    });
}

fn install_chinese_font(context: &egui::Context) {
    let mut candidates = vec![
        PathBuf::from(r"C:\Windows\Fonts\msyh.ttc"),
        PathBuf::from(r"C:\Windows\Fonts\msyhbd.ttc"),
        PathBuf::from(r"C:\Windows\Fonts\simhei.ttf"),
        PathBuf::from("/System/Library/Fonts/PingFang.ttc"),
        PathBuf::from("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
    ];
    if let Some(windows_directory) = std::env::var_os("WINDIR") {
        candidates.insert(
            0,
            PathBuf::from(windows_directory)
                .join("Fonts")
                .join("msyh.ttc"),
        );
    }
    let Some(bytes) = candidates
        .into_iter()
        .find_map(|path| std::fs::read(path).ok())
    else {
        return;
    };
    let font = egui::FontData::from_owned(bytes);
    let mut fonts = egui::FontDefinitions::default();
    fonts
        .font_data
        .insert("astrodrizzle_chinese".to_string(), font.into());
    if let Some(proportional) = fonts.families.get_mut(&egui::FontFamily::Proportional) {
        proportional.insert(0, "astrodrizzle_chinese".to_string());
    }
    context.set_fonts(fonts);
}

mod theme {
    use eframe::egui::Color32;

    pub const BACKGROUND: Color32 = Color32::from_rgb(0x12, 0x14, 0x18);
    pub const PANEL: Color32 = Color32::from_rgb(0x18, 0x1B, 0x22);
    pub const VIEWPORT: Color32 = Color32::from_rgb(0x0B, 0x0C, 0x0F);
    pub const INPUT: Color32 = Color32::from_rgb(0x10, 0x12, 0x16);
    pub const BUTTON: Color32 = Color32::from_rgb(0x23, 0x28, 0x33);
    pub const BUTTON_HOVER: Color32 = Color32::from_rgb(0x2C, 0x33, 0x41);
    pub const BUTTON_PRESSED: Color32 = Color32::from_rgb(0x1C, 0x20, 0x29);
    pub const BORDER: Color32 = Color32::from_rgb(0x2A, 0x30, 0x3D);
    pub const BORDER_ACTIVE: Color32 = Color32::from_rgb(0x4A, 0x54, 0x6A);
    pub const GOLD_DARK: Color32 = Color32::from_rgb(0x3A, 0x32, 0x22);
    pub const GOLD: Color32 = Color32::from_rgb(0xD0, 0xB6, 0x8C);
    pub const BLUE: Color32 = Color32::from_rgb(0x2B, 0x4C, 0x7E);
    pub const BLUE_LIGHT: Color32 = Color32::from_rgb(0x5A, 0xA9, 0xE6);
    pub const SECONDARY_TEXT: Color32 = Color32::from_rgb(0xD5, 0xD9, 0xE2);
    pub const HINT: Color32 = Color32::from_rgb(0x8E, 0x98, 0xA8);
}
