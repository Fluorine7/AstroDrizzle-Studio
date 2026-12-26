#include "window.hpp"
#include "analysis.hpp"
#include "app_info.hpp"
#include "compact.hpp"
#include "export_dialog.hpp"
#include "frame_cache_picker.hpp"
#include <QtWidgets>
#include <cmath>
#include <numeric>
#include <stdexcept>
#ifdef Q_OS_WIN
#include <qt_windows.h>
#include <dwmapi.h>
#elif defined(Q_OS_MACOS)
#include <mach/mach.h>
#endif

namespace {
const QString frameCounterFormat = QStringLiteral("%1/%2 (帧#%3) %4");
const QString keepFormat = QStringLiteral("%1% (%2 帧)");

// Allow space for the active preview, the next filter pass and scratch.
size_t gridCacheBudget() {
    quint64 available = 256ULL << 20;
#ifdef Q_OS_WIN
    MEMORYSTATUSEX memory{};
    memory.dwLength = sizeof(memory);
    if (GlobalMemoryStatusEx(&memory))
        available = memory.ullAvailPhys;
#elif defined(Q_OS_MACOS)
    vm_statistics64_data_t vm{};
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    const auto host = mach_host_self();
    if (host_statistics64(host, HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&vm), &count) == KERN_SUCCESS)
        available = (quint64(vm.free_count) + vm.inactive_count) * vm_page_size;
    mach_port_deallocate(mach_task_self(), host);
#endif
    return size_t(std::min<quint64>(768ULL << 20, available / 4));
}

int suggestedTarget(const QString &path, const astro::Sequence &source, int fallback) {
    // Generic FITS folders (e.g. "lights") often contain target-named files.
    // Ignore unrelated ancestors and the number of frames in a recording.
    const auto name = QFileInfo(path).fileName().toLower() + " " + source.frames.front().name.toLower();
    if (name.contains("iss") && source.frames.size() < 120)
        return 2;
    if (name.contains("moon") || name.contains("lunar") || name.contains("sun") ||
        name.contains("solar") || name.contains("月") || name.contains("太阳"))
        return 1;
    if (name.contains("planet") || name.contains("jupiter") || name.contains("saturn") ||
        name.contains("mars") || name.contains("木星") || name.contains("土星") || name.contains("火星"))
        return 0;
    return fallback;
}

// Let Qt route scrolling to the enclosing viewport, even when this control
// has focus. Popup lists and the image canvas keep their own wheel handling.
template <class Control> class WheelPassthrough : public Control {
  public:
    using Control::Control;

  protected:
    void wheelEvent(QWheelEvent *event) override {
        for (auto *p = this->parentWidget(); p; p = p->parentWidget()) {
            if (auto *area = qobject_cast<QScrollArea *>(p)) {
                auto *viewport = area->viewport();
                QWheelEvent scroll(viewport->mapFromGlobal(event->globalPosition()), event->globalPosition(),
                                   event->pixelDelta(), event->angleDelta(), event->buttons(),
                                   event->modifiers(), event->phase(), event->inverted(), event->source(),
                                   event->pointingDevice());
                QCoreApplication::sendEvent(viewport, &scroll);
                event->setAccepted(scroll.isAccepted());
                return;
            }
        }
        event->ignore();
    }
};

// Native arrows can disappear when the platform style is combined with QSS.
// Draw at logical pixel size so disclosure controls also work on Retina/HiDPI.
void drawChevron(QWidget *widget, bool down) {
    QPainter painter(widget);
    painter.setRenderHint(QPainter::Antialiasing);
    painter.setPen(QPen(widget->isEnabled() ? QColor("#A8B5C9") : QColor("#626E80"), 1.6,
                        Qt::SolidLine, Qt::RoundCap, Qt::RoundJoin));
    painter.translate(widget->width() - 15., widget->height() * .5);
    if (!down)
        painter.rotate(-90.);
    painter.drawPolyline(QPolygonF{{-4., -2.}, {0., 2.}, {4., -2.}});
}

class ChoiceBox final : public WheelPassthrough<QComboBox> {
    void paintEvent(QPaintEvent *event) override {
        QComboBox::paintEvent(event);
        drawChevron(this, true);
    }
};

class SectionHeader final : public QPushButton {
  public:
    explicit SectionHeader(const QString &title) : QPushButton(title) {
        setProperty("role", "sectionHeader");
        setCheckable(true);
        setChecked(true);
        setToolTip("点击展开或收起本组设置");
    }

  protected:
    void paintEvent(QPaintEvent *event) override {
        QPushButton::paintEvent(event);
        drawChevron(this, isChecked());
    }
};

class ControlsScrollArea final : public QScrollArea {
  public:
    QSize minimumSizeHint() const override {
        QSize minimum = QScrollArea::minimumSizeHint();
        const int content = widget() ? widget()->minimumSizeHint().width() : 0;
        const int chrome = 2 * frameWidth() + verticalScrollBar()->sizeHint().width();
        minimum.setWidth(std::max(320, content + chrome));
        return minimum;
    }

  protected:
    void wheelEvent(QWheelEvent *event) override {
        if (event->pixelDelta().y() != 0 && event->angleDelta().isNull()) {
            auto *bar = verticalScrollBar();
            const int before = bar->value();
            bar->setValue(before - event->pixelDelta().y());
            event->setAccepted(before != bar->value());
            return;
        }
        QScrollArea::wheelEvent(event);
    }

    bool eventFilter(QObject *object, QEvent *event) override {
        if (object == widget() && event->type() == QEvent::LayoutRequest)
            updateGeometry();
        return QScrollArea::eventFilter(object, event);
    }
};

QChar widestDigit(const QFontMetricsF &metrics) {
    const QString digits = QStringLiteral("0123456789");
    return *std::max_element(digits.begin(), digits.end(), [&](QChar a, QChar b) {
        return metrics.horizontalAdvance(a) < metrics.horizontalAdvance(b);
    });
}

int frameCounterWidth(const QLabel &label, qsizetype count) {
    const QFontMetricsF metrics(label.font(), &label);
    if (!count)
        return qCeil(metrics.horizontalAdvance(QStringLiteral("未提取帧")));
    const QString field(QString::number(count).size(), widestDigit(metrics));
    const QString prefix = frameCounterFormat.arg(field, field, field);
    return qCeil(std::max(metrics.horizontalAdvance(prefix.arg("✓")),
                          metrics.horizontalAdvance(prefix.arg("✗"))));
}

QPushButton *button(const QString &text, QLayout *layout, const char *accent = nullptr) {
    auto *item = new QPushButton(text);
    layout->addWidget(item);
    if (accent)
        item->setProperty("accent", accent);
    return item;
}
void reserveButtonSize(QPushButton *item, const QString &alternate) {
    const QString initial = item->text();
    item->ensurePolished();
    const QSize initialSize = item->sizeHint();
    item->setText(alternate);
    item->setFixedSize(initialSize.expandedTo(item->sizeHint()));
    item->setText(initial);
}
QCheckBox *check(const QString &label, QLayout *layout, bool checked = false) {
    auto *item = new QCheckBox(label);
    item->setChecked(checked);
    layout->addWidget(item);
    return item;
}
QLabel *hint(const QString &text, QLayout *layout) {
    auto *label = new QLabel(text);
    label->setProperty("role", "hint");
    label->setWordWrap(true);
    layout->addWidget(label);
    return label;
}
QComboBox *combo(const QStringList &labels = {}) {
    auto *item = new ChoiceBox;
    item->setProperty("role", "choice");
    item->setSizeAdjustPolicy(QComboBox::AdjustToContents);
    item->addItems(labels);
    return item;
}
QHBoxLayout *row(QVBoxLayout *parent) {
    auto *layout = new QHBoxLayout;
    layout->setSpacing(10);
    parent->addLayout(layout);
    return layout;
}
QFormLayout *form(QVBoxLayout *parent) {
    auto *layout = new QFormLayout;
    layout->setHorizontalSpacing(0);
    layout->setVerticalSpacing(8);
    layout->setLabelAlignment(Qt::AlignLeft | Qt::AlignVCenter);
    layout->setRowWrapPolicy(QFormLayout::WrapLongRows);
    layout->setFieldGrowthPolicy(QFormLayout::AllNonFixedFieldsGrow);
    parent->addLayout(layout);
    return layout;
}
QFormLayout *wrappingToolbar() {
    auto *toolbar = new QFormLayout;
    toolbar->setContentsMargins(10, 6, 10, 6);
    toolbar->setHorizontalSpacing(20);
    toolbar->setVerticalSpacing(8);
    toolbar->setFieldGrowthPolicy(QFormLayout::AllNonFixedFieldsGrow);
    toolbar->setRowWrapPolicy(QFormLayout::WrapLongRows);
    toolbar->setLabelAlignment(Qt::AlignLeft | Qt::AlignVCenter);
    return toolbar;
}
QVBoxLayout *section(const QString &name, QVBoxLayout *parent) {
    auto *box = new QFrame;
    box->setProperty("role", "section");
    parent->addWidget(box);
    auto *panel = new QVBoxLayout(box);
    panel->setContentsMargins(0, 0, 0, 0);
    panel->setSpacing(0);
    auto *heading = new SectionHeader(name);
    panel->addWidget(heading);
    auto *body = new QWidget;
    body->setProperty("role", "sectionBody");
    panel->addWidget(body);
    QObject::connect(heading, &QPushButton::toggled, body, &QWidget::setVisible);
    auto *inner = new QVBoxLayout(body);
    inner->setContentsMargins(14, 2, 14, 14);
    inner->setSpacing(10);
    return inner;
}

void setAdviceText(QLabel *label, const QString &text = {}) {
    label->setText(text);
    label->setVisible(!text.isEmpty());
}
QDoubleSpinBox *number(double low, double high, double value, int precision = 2,
                       const QString &suffix = {}) {
    auto *box = new WheelPassthrough<QDoubleSpinBox>;
    box->setDecimals(precision);
    box->setRange(low, high);
    box->setValue(value);
    box->setSuffix(suffix);
    return box;
}
QSpinBox *sideLength(int value) {
    auto *box = new WheelPassthrough<QSpinBox>;
    box->setRange(64, 4096);
    box->setSingleStep(16);
    box->setSuffix(" px");
    box->setValue(value);
    box->hide();
    return box;
}
void sizes(QComboBox *box, const std::vector<int> &sides) {
    for (int n : sides)
        box->addItem(QString("%1 × %1 px").arg(n), n);
}

void showAbout(QWidget *parent) {
    auto *dialog = new QDialog(parent, Qt::Dialog | Qt::WindowTitleHint | Qt::WindowCloseButtonHint);
    dialog->setAttribute(Qt::WA_DeleteOnClose);
    dialog->setWindowTitle(QStringLiteral("关于 %1").arg(QCoreApplication::applicationName()));
    auto *layout = new QVBoxLayout(dialog);
    layout->setSizeConstraint(QLayout::SetFixedSize);
    layout->setContentsMargins(38, 24, 38, 20);
    layout->setSpacing(8);

    auto *logo = new QLabel;
    logo->setPixmap(QIcon(":/ui/about.png").pixmap(QSize(96, 96), dialog->devicePixelRatioF()));
    layout->addWidget(logo, 0, Qt::AlignHCenter);
    auto *name = new QLabel(QCoreApplication::applicationName());
    name->setObjectName("aboutName");
    layout->addWidget(name, 0, Qt::AlignHCenter);
    auto *version = new QLabel(QStringLiteral("版本 %1").arg(QCoreApplication::applicationVersion()));
    version->setObjectName("aboutVersion");
    version->setTextInteractionFlags(Qt::TextSelectableByMouse);
    layout->addWidget(version, 0, Qt::AlignHCenter);
    auto *credit = new QLabel(QString::fromUtf8(appCopyright));
    credit->setTextInteractionFlags(Qt::TextSelectableByMouse);
    layout->addWidget(credit, 0, Qt::AlignHCenter);
    layout->addSpacing(10);
    auto *close = new QPushButton("关闭");
    close->setDefault(true);
    close->setMinimumWidth(88);
    layout->addWidget(close, 0, Qt::AlignHCenter);
    QObject::connect(close, &QPushButton::clicked, dialog, &QDialog::accept);
    dialog->open();
}
} // namespace

AstroWindow::AstroWindow()
    : AstroWindow(QOperatingSystemVersion::currentType() == QOperatingSystemVersion::Windows,
                  astro::FrameCacheOptions{}.memoryLimit) {}

AstroWindow::AstroWindow(bool enableCachePicker, qint64 frameMemoryLimit)
    : frameMemoryLimit(frameMemoryLimit) {
    if (enableCachePicker)
        cachePicker = new FrameCachePicker(this);
    const auto name = QCoreApplication::applicationName();
    setWindowTitle(QStringLiteral("%1 v%2 — 行星 / 月面 / 空间站幸运成像 Drizzle 工具   ·   %3")
                       .arg(name, QCoreApplication::applicationVersion(), QString::fromUtf8(appCopyright)));
    auto *help = menuBar()->addMenu(QStringLiteral("帮助(&H)"));
    auto *about = new QAction(QStringLiteral("关于 %1").arg(name), help);
    // Assign the role before insertion so macOS moves About into the application menu.
    about->setMenuRole(QAction::AboutRole);
#ifdef Q_OS_WIN
    about->setShortcut(QKeySequence::HelpContents);
#endif
    connect(about, &QAction::triggered, this, [this] { showAbout(this); });
    help->addAction(about);
    const auto available = screen()->availableGeometry().size();
    resize(std::min(1440, available.width() - 32), std::min(900, available.height() - 32));
    lastVideo = QStandardPaths::writableLocation(QStandardPaths::DownloadLocation);
    lastFits = QDir::homePath();
    timer = new QTimer(this);
    adviceTimer = new QTimer(this);
    adviceTimer->setObjectName("kernelAdviceTimer");
    adviceTimer->setSingleShot(true);
    connect(timer, &QTimer::timeout, this, [this] {
        if (!scrub->isSliderDown())
            step(1);
    });
    connect(adviceTimer, &QTimer::timeout, this, [this] { requestAdvice(Advice::Pending); });
    auto *center = new QWidget;
    setCentralWidget(center);
    auto *root = new QVBoxLayout(center);
    root->setContentsMargins(12, 10, 12, 8);
    root->setSpacing(8);
    auto *split = new QSplitter(Qt::Horizontal);
    split->setHandleWidth(8);
    split->setChildrenCollapsible(false);
    root->addWidget(split, 1);
    auto *column = new QWidget;
    column->setObjectName("settingsColumn");
    auto *side = new QVBoxLayout(column);
    side->setContentsMargins(0, 0, 0, 0);
    side->setSpacing(10);
    auto *scroll = new ControlsScrollArea;
    scroll->setWidgetResizable(true);
    // Reserve the gutter so folding a section never shifts the other fields sideways.
    scroll->setVerticalScrollBarPolicy(Qt::ScrollBarAlwaysOn);
    controls = new QWidget;
    buildControls(controls);
    scroll->setWidget(controls);
    side->addWidget(scroll, 1);
    auto *finish = row(side);
    finish->setContentsMargins(0, 0, 12, 0);
    drizzleButton = button("3. 执行 Drizzle 重建", finish, "gold");
    exportButton = button("导出结果文件…", finish);
    connect(drizzleButton, &QPushButton::clicked, this, [this] { requestAdvice(Advice::Rebuild); });
    connect(exportButton, &QPushButton::clicked, this, &AstroWindow::exportImage);
    finish->setStretch(0, 3);
    finish->setStretch(1, 2);
    column->setMaximumWidth(460);
    split->addWidget(column);
    auto *right = new QWidget;
    buildViewer(right);
    split->addWidget(right);
    split->setStretchFactor(1, 1);
    split->setSizes({396, 980});
    auto *statusLine = row(root);
    status = new QLabel("就绪");
    status->setTextFormat(Qt::PlainText);
    status->setSizePolicy(QSizePolicy::Ignored, QSizePolicy::Preferred);
    statusLine->addWidget(status, 1);
    progress = new QProgressBar;
    progress->setFixedWidth(260);
    progress->setValue(0);
    statusLine->addWidget(progress);
    cancel = button("取消", statusLine);
    cancel->setToolTip("停止当前任务 (Esc)");
    connect(cancel, &QPushButton::clicked, this, [this] {
        if (worker) {
            stop = true;
            updateState();
            status->setText("正在取消…");
        }
    });
    modeChanged();
    refreshSelection();
    log->appendPlainText("AstroDrizzle Studio 已就绪。支持 FITS 序列、SER 和 AVI 视频。");
}
AstroWindow::~AstroWindow() {
    if (worker) {
        stop = true;
        worker->wait();
    }
}
void AstroWindow::buildControls(QWidget *pane) {
    auto *left = new QVBoxLayout(pane);
    left->setContentsMargins(0, 0, 4, 0);
    left->setSpacing(12);
    auto *input = section("数据导入", left);
    auto *files = row(input);
    auto *openVideo = button("打开 AVI / SER 文件", files);
    auto *openFits = button("打开 FITS 文件夹", files);
    connect(openVideo, &QPushButton::clicked, this, [this] {
        const auto file = QFileDialog::getOpenFileName(this, "打开 AVI / SER 文件", lastVideo,
                                                       "录像 (*.avi *.ser *.AVI *.SER)");
        if (!file.isEmpty()) {
            lastVideo = QFileInfo(file).absolutePath();
            openSource(file);
        }
    });
    connect(openFits, &QPushButton::clicked, this, [this] {
        const auto dir = QFileDialog::getExistingDirectory(this, "打开 FITS 文件夹", lastFits);
        if (!dir.isEmpty()) {
            lastFits = dir;
            openSource(dir);
        }
    });
    sourceLabel = hint("未加载数据", input);
    sourceLabel->setObjectName("sourceLabel");
    sourceLabel->setSizePolicy(QSizePolicy::Ignored, QSizePolicy::Preferred);
    auto *fields = form(input);
    mode = combo({"行星 / 缓慢漂移 (土星/木星/火星)", "月面 / 太阳表面 (多点地貌对齐 AP)",
                  "空间站 / 高速凌过 (自动背景抠除)"});
    mode->setToolTip("加载时可以直接改目标。扫描中或扫描后切换目标，会自动按新模式扫描已加载的素材。");
    fields->addRow("目标模式", mode);
    const int labelWidth = QFontMetrics(mode->font(), mode).horizontalAdvance("水滴核类型") + 12;
    sensor = combo({"彩色 Bayer (OSC)", "黑白 Mono"});
    fields->addRow("相机类型", sensor);
    pattern = combo();
    pattern->setToolTip("切换 Bayer 阵型会保留已提取帧。月面仅互换红蓝时还可保留配准。");
    for (auto p : {"GBRG", "RGGB", "GRBG", "BGGR"})
        pattern->addItem(QString("%1 (PixInsight/Siril 显示序)").arg(p), p);
    fields->addRow("拜耳阵型", pattern);
    auto *crops = new QHBoxLayout;
    crops->setSpacing(8);
    crop = combo();
    crop->addItem("原分辨率 (传感器全画幅)", -2);
    sizes(crop, {128, 192, 256, 384, 512, 768, 1024});
    crop->addItem("最大正方形 (传感器短边)", -1);
    crop->addItem("自定义像素…", 0);
    crop->setCurrentIndex(1);
    cropCustom = sideLength(320);
    crops->addWidget(crop, 1);
    crops->addWidget(cropCustom);
    fields->addRow("裁切大小", crops);
    if (cachePicker) {
        fields->addRow("缓存路径", cachePicker);
        closeSourceButton = button("关闭当前素材并释放缓存", input);
        closeSourceButton->setToolTip("释放当前素材的帧缓存和重建结果，保留原文件及已导出的文件。");
        connect(closeSourceButton, &QPushButton::clicked, this, &AstroWindow::closeSource);
    }
    extractButton = button("1. 扫描并提取帧", input, "primary");
    auto *registration = section("配准与选帧", left);
    alignButton = button("2. 亚像素配准与质量评分", registration, "primary");
    auto *retain = row(registration);
    auto *keepCaption = new QLabel("保留比例");
    keepCaption->setMinimumWidth(labelWidth - retain->spacing());
    retain->addWidget(keepCaption);
    keep = new WheelPassthrough<QSlider>(Qt::Horizontal);
    keep->setObjectName("keepSlider");
    keep->setMinimumWidth(64);
    keep->setRange(1, 100);
    keep->setValue(50);
    keep->setTracking(false);
    retain->addWidget(keep, 1);
    keepLabel = new QLabel;
    keepLabel->setObjectName("keepCount");
    keepLabel->setAlignment(Qt::AlignRight | Qt::AlignVCenter);
    retain->addWidget(keepLabel);
    restoreButton = button("恢复全部", retain);
    auto *keepOptions = row(registration);
    autoKeep = check("自动推荐保留比例", keepOptions, true);
    autoKeep->setToolTip("配准或调整倍率、消旋等参数后更新推荐。手动调整比例后，点击「推荐比例」恢复自动推荐。");
    keepOptions->addStretch();
    keepButton = button("推荐比例", keepOptions);
    keepHint = hint({}, registration);
    keepHint->hide();
    apRow = new QWidget;
    apRow->setProperty("role", "sectionBody");
    auto *apLayout = new QHBoxLayout(apRow);
    apLayout->setContentsMargins(0, 0, 0, 0);
    apLayout->setSpacing(12);
    auto *apCaption = new QLabel("AP 区块");
    apCaption->setMinimumWidth(labelWidth - apLayout->spacing());
    apLayout->addWidget(apCaption);
    ap = combo();
    ap->addItem("自动 (推荐)", 0);
    sizes(ap, {48, 64, 96, 128, 192, 256});
    apLayout->addWidget(ap, 1);
    apOverlay = check("显示 AP 网格", apLayout, true);
    registration->addWidget(apRow);
    auto *derotForm = form(registration);
    derot = combo({"关闭 (赤道仪 / 短时凌过)", "自动图像测算 (推荐)", "手动输入速率",
                   "经纬仪公式计算 (纬度/高度/方位)"});
    derotForm->addRow("消旋模式", derot);
    derot->setToolTip("月面配准会按场旋预测 AP 位置。更改消旋模式或速率后，重新配准可更新定位。");
    angleBox = new QWidget;
    angleBox->setProperty("role", "sectionBody");
    auto *angleLayout = new QVBoxLayout(angleBox);
    angleLayout->setContentsMargins(0, 0, 0, 0);
    angleLayout->setSpacing(8);
    auto *rateForm = form(angleLayout);
    auto *angles = new QHBoxLayout;
    angles->setSpacing(10);
    rateForm->addRow("速率 / 偏移", angles);
    rate = number(-30, 30, 0, 3, " °/min");
    rate->setObjectName("rotationRate");
    epoch = number(-180, 180, 0, 2, " °");
    angles->addWidget(rate);
    angles->addWidget(epoch);
    formulaBox = new QWidget;
    formulaBox->setProperty("role", "sectionBody");
    auto *location = new QFormLayout(formulaBox);
    location->setContentsMargins(0, 0, 0, 0);
    location->setVerticalSpacing(8);
    location->setHorizontalSpacing(0);
    latitude = number(-90, 90, 22.54);
    altitude = number(0, 89.5, 45);
    azimuth = number(0, 360, 180);
    location->addRow("观测纬度", latitude);
    location->addRow("目标高度角", altitude);
    location->addRow("目标方位角", azimuth);
    auto *calculate = new QPushButton("按天体位置计算速率");
    location->addRow(calculate);
    angleLayout->addWidget(formulaBox);
    connect(calculate, &QPushButton::clicked, this, [this] {
        rate->setValue(astro::altAzRate(latitude->value(), altitude->value(), azimuth->value()));
    });
    rotationButton = button("自动测算场旋", angleLayout);
    registration->addWidget(angleBox);

    auto *stack = section("Drizzle 重建设置", left);
    auto *projection = form(stack);
    scale = combo();
    for (double f : {1., 1.5, 2., 2.5, 3., 4.})
        scale->addItem(QString("%1 ×").arg(f, 0, 'f', 1), f);
    scale->setCurrentIndex(2);
    projection->addRow("放大倍率", scale);
    output = combo();
    output->addItem("自动匹配 (裁切×倍率)", 0);
    sizes(output, {128, 256, 384, 512, 768, 1024, 1536, 2048});
    output->addItem("自定义像素…", -1);
    auto *dimensions = new QHBoxLayout;
    dimensions->setSpacing(8);
    dimensions->addWidget(output, 1);
    outCustom = sideLength(640);
    dimensions->addWidget(outCustom);
    projection->addRow("输出画幅", dimensions);
    kernel = combo({"Gaussian 高斯核 (平滑)", "Square 方形核 (高锐)"});
    projection->addRow("水滴核类型", kernel);
    auto *parameters = new QHBoxLayout;
    parameters->setSpacing(10);
    param = number(.15, 1.5, .35);
    param->setObjectName("kernelWidth");
    param->setSingleStep(.05);
    parameters->addWidget(param, 1);
    kernelButton = button("自动推荐", parameters);
    paramLabel = new QLabel("核半径 σ");
    projection->addRow(paramLabel, parameters);
    autoKernel = check("配准/调参后自动推荐核参数", stack, true);
    autoKernel->setToolTip("完成配准后，根据亚像素覆盖密度推荐核参数。");
    kernelHint = hint({}, stack);
    kernelHint->hide();
    normalize = check("逐帧光度归一化 (消除薄云闪烁)", stack, true);
    weighted = check("质量加权叠加", stack);
    rgb = check("自动校正 RGB 色差", stack, true);
    gridSuppression = combo({"自动检测 (推荐)", "始终抑制", "关闭抑制"});
    gridLabel = new QLabel("Bayer 格纹");
    projection->addRow(gridLabel, gridSuppression);
    gridSuppression->setToolTip("自动模式分别检测局部彩色条纹和明暗棋盘纹。始终抑制可能减弱同尺度纹理。"
                                "关闭抑制仍保留高斯核的红、蓝采样中心校正。");
    chroma = check("抑制凌过色块", stack);
    detail = check("保留凌过细节", stack);
    // QFormLayout excludes inter-column spacing from its wrap decision. Include
    // the gap in the label width so a field that just fits still shows its text.
    for (auto *layout : {fields, derotForm, rateForm, location, projection}) {
        for (int i = 0; i < layout->rowCount(); ++i) {
            if (auto *label = layout->itemAt(i, QFormLayout::LabelRole); label && label->widget()) {
                label->widget()->setMinimumWidth(labelWidth);
                label->widget()->setContentsMargins(0, 0, 10, 0);
            }
        }
    }
    left->addStretch();
    idleOnly = {openVideo, openFits, crop, cropCustom, registration->parentWidget(), stack->parentWidget()};
    if (cachePicker)
        idleOnly.push_back(cachePicker);
    connect(mode, &QComboBox::currentIndexChanged, this, [this](int index) {
        if (!loaded || activeJob == JobKind::Load)
            loadTarget = index;
        if (activeJob == JobKind::Load)
            return; // The old session must stay intact until the new input commits.
        if (activeJob == JobKind::Scan) {
            restartScan = true;
            cancel->click();
            return;
        }
        const bool scanned = bool(data);
        modeChanged();
        if (scanned)
            runExtract();
    });
    connect(mode, &QComboBox::activated, this, [this](int index) {
        // Explicitly selecting the already displayed default counts too.
        if (!loaded || activeJob == JobKind::Load)
            loadTarget = index;
    });
    for (auto *box : {sensor, pattern})
        connect(box, &QComboBox::currentIndexChanged, this, &AstroWindow::cameraChanged);
    auto cropChanged = [this] {
        if (applying)
            return;
        clearExtraction();
        refreshSelection();
        refreshFrame(true);
    };
    connect(crop, &QComboBox::currentIndexChanged, this, cropChanged);
    connect(cropCustom, &QSpinBox::valueChanged, this, cropChanged);
    connect(ap, &QComboBox::currentIndexChanged, this, [this] {
        if (alignment)
            status->setText("AP 区块已更改，请重新配准");
        clearAlignment();
        clearResult();
        refreshSelection();
        refreshFrame();
    });
    connect(apOverlay, &QCheckBox::toggled, this, [this] { refreshFrame(); });
    connect(restoreButton, &QPushButton::clicked, this, [this] { restoreAll(); });
    connect(keep, &QSlider::sliderPressed, adviceTimer, &QTimer::stop);
    connect(keep, &QSlider::sliderMoved, this, &AstroWindow::previewKeep);
    connect(keep, &QSlider::sliderReleased, this, [this] { scheduleAdvice(); });
    connect(keep, &QSlider::valueChanged, this, [this](int percent) {
        if (!applying) {
            manualKeep = true;
            keepPending = false;
            setAdviceText(keepHint);
            const int before = frameIndex;
            const bool hadResult = bool(image);
            clearResult();
            previewKeep(percent);
            if (filter->currentIndex() == 1)
                rebuildPlaylist();
            updateState();
            if (hadResult || before != frameIndex)
                refreshFrame();
            scheduleAdvice();
        }
    });
    connect(extractButton, &QPushButton::clicked, this, [this] { runExtract(); });
    connect(alignButton, &QPushButton::clicked, this, [this] { runAlign(); });
    connect(rotationButton, &QPushButton::clicked, this, [this] { requestAdvice(Advice::Rotation); });
    connect(keepButton, &QPushButton::clicked, this, [this] { requestAdvice(Advice::Keep); });
    connect(kernelButton, &QPushButton::clicked, this, [this] { requestAdvice(Advice::Kernel); });
    auto change = [this] {
        if (!applying) {
            clearResult();
            updateState();
            refreshFrame();
            scheduleAdvice(true);
        }
    };
    for (auto *box : {output, scale})
        connect(box, &QComboBox::currentIndexChanged, this, change);
    connect(derot, &QComboBox::currentIndexChanged, this, [this, change](int index) {
        QSignalBlocker block(rate);
        rate->setValue(index == 1 ? automaticRate.value_or(0.) : index == 2 ? manualRate
                                                               : index == 3 ? formulaRate : 0.);
        change();
    });
    connect(rate, &QDoubleSpinBox::valueChanged, this, [this, change](double value) {
        if (derot->currentIndex() == 2)
            manualRate = value;
        else if (derot->currentIndex() == 3)
            formulaRate = value;
        change();
    });
    connect(epoch, &QDoubleSpinBox::valueChanged, this, change);
    connect(outCustom, &QSpinBox::valueChanged, this, change);
    connect(kernel, &QComboBox::currentIndexChanged, this, [this, change] {
        {
            QSignalBlocker block(param);
            param->setValue(kernel->currentIndex() ? .65 : .35);
        }
        change();
    });
    auto invalidateResult = [this] {
        if (!applying) {
            clearResult();
            updateState();
            refreshFrame();
        }
    };
    connect(param, &QDoubleSpinBox::valueChanged, this, invalidateResult);
    connect(gridSuppression, &QComboBox::currentIndexChanged, this, &AstroWindow::updateGrid);
    for (auto *v : {normalize, chroma, detail})
        connect(v, &QCheckBox::toggled, this, invalidateResult);
    for (auto *v : {rgb, weighted})
        connect(v, &QCheckBox::toggled, this, change);
    connect(autoKeep, &QCheckBox::toggled, this, [this](bool enabled) {
        if (enabled) {
            manualKeep = false;
            scheduleAdvice(true);
        } else {
            keepPending = false;
            setAdviceText(keepHint);
        }
    });
    connect(autoKernel, &QCheckBox::toggled, this, [this] { scheduleAdvice(); });
}

void AstroWindow::buildViewer(QWidget *parent) {
    auto *layout = new QVBoxLayout(parent);
    layout->setContentsMargins(0, 0, 0, 0);
    layout->setSpacing(8);
    auto *toolbar = wrappingToolbar();
    layout->addLayout(toolbar);

    auto *selectors = new QWidget;
    selectors->setSizePolicy(QSizePolicy::Fixed, QSizePolicy::Fixed);
    auto *fields = new QHBoxLayout(selectors);
    fields->setContentsMargins(0, 0, 0, 0);
    fields->setSpacing(8);
    fields->addWidget(new QLabel("视图"));
    view = combo({"Drizzle 结果", "对齐后单帧 (配准居中检查)", "单帧原始 / 验色",
                  "对齐单帧 vs Drizzle 对比", "权重覆盖图 (Weight Map)"});
    view->setCurrentIndex(2);
    fields->addWidget(view);
    fields->addSpacing(10);
    fields->addWidget(new QLabel("拉伸"));
    stretch =
        combo({"Gamma (0.55)", "Arcsinh 保色", "Linear 线性", "无 (不拉伸)", "极暗强拉 (查卫星/接缝)"});
    fields->addWidget(stretch);

    auto *actions = new QHBoxLayout;
    actions->setSpacing(5);
    whiteBalance = check("中性白平衡预览", actions, true);
    whiteBalance->setSizePolicy(QSizePolicy::Fixed, QSizePolicy::Fixed);
    whiteBalance->setAttribute(Qt::WA_LayoutUsesWidgetRect);
    actions->addStretch();
    actions->addSpacing(14);
    auto *fit = button("适应", actions);
    auto *one = button("1:1", actions);
    auto *four = button("4×", actions);
    for (auto *zoom : {fit, one, four}) {
        zoom->setAttribute(Qt::WA_LayoutUsesWidgetRect);
        zoom->setMinimumWidth(44);
    }
    toolbar->addRow(selectors, actions);
    auto *split = new QSplitter(Qt::Vertical);
    split->setHandleWidth(9);
    layout->addWidget(split, 1);
    auto *preview = new QWidget;
    auto *top = new QVBoxLayout(preview);
    top->setContentsMargins(0, 0, 0, 0);
    top->setSpacing(4);
    canvas = new AstroCanvas(preview);
    canvas->setObjectName("previewCanvas");
    top->addWidget(canvas, 1);
    auto *readout = row(top);
    readout->setContentsMargins(10, 2, 10, 2);
    zoomLabel = new QLabel;
    zoomLabel->setProperty("role", "hint");
    zoomLabel->setSizePolicy(QSizePolicy::Ignored, QSizePolicy::Preferred);
    readout->addWidget(zoomLabel, 1);
    angleLabel = new QLabel;
    angleLabel->setObjectName("previewRotation");
    angleLabel->hide();
    readout->addWidget(angleLabel);
    psf = new QLabel("BXT PSF 推荐 –");
    psf->setProperty("role", "psf");
    readout->addWidget(psf);
    canvas->info = [this](const QString &text) { zoomLabel->setText(text); };
    connect(fit, &QPushButton::clicked, canvas, &AstroCanvas::fit);
    connect(one, &QPushButton::clicked, this, [this] { canvas->magnify(1); });
    connect(four, &QPushButton::clicked, this, [this] { canvas->magnify(4); });
    connect(view, &QComboBox::currentIndexChanged, this, [this] { refreshFrame(true); });
    connect(stretch, &QComboBox::currentIndexChanged, this, [this] { refreshFrame(); });
    connect(whiteBalance, &QCheckBox::toggled, this, [this] { refreshFrame(); });
    playBar = new QWidget;
    playBar->setObjectName("playbackBar");
    auto *controlsRow = wrappingToolbar();
    playBar->setLayout(controlsRow);
    auto *navigation = new QWidget;
    navigation->setProperty("role", "navigation");
    navigation->setSizePolicy(QSizePolicy::Fixed, QSizePolicy::Fixed);
    auto *bar = new QHBoxLayout(navigation);
    bar->setContentsMargins(0, 0, 0, 0);
    bar->setSpacing(7);
    play = button("▶ 播放", bar);
    reserveButtonSize(play, "⏸ 暂停");
    prev = button("◀", bar);
    next = button("▶", bar);
    bar->addSpacing(6);
    fps = combo({"5 fps", "10 fps", "15 fps", "25 fps"});
    fps->setCurrentIndex(1);
    bar->addWidget(fps);
    filter = combo({"仅有效帧 (跳过剔除)", "全局质量 Top N%", "全部帧 (含已剔除)"});
    filter->setToolTip("全局质量按整帧排序。月面各 AP 按局部质量和采样位置独立选帧。");
    bar->addWidget(filter);
    playbackOrder = combo({"帧号排序", "质量排序"});
    playbackOrder->setObjectName("playbackOrder");
    playbackOrder->setToolTip("按原始帧号或质量从高到低浏览。切换顺序保留当前帧，不影响叠加选帧。");
    bar->addWidget(playbackOrder);
    auto *timeline = new QHBoxLayout;
    timeline->setSpacing(14);
    scrub = new WheelPassthrough<QSlider>(Qt::Horizontal);
    scrub->setObjectName("playbackSlider");
    scrub->setMinimumWidth(100);
    scrub->setRange(0, 0);
    timeline->addWidget(scrub, 1);
    playLabel = new QLabel("未提取帧");
    playLabel->setAlignment(Qt::AlignRight | Qt::AlignVCenter);
    timeline->addWidget(playLabel);
    toggle = button("剔除当前帧", timeline);
    reserveButtonSize(toggle, "恢复当前帧");
    controlsRow->addRow(navigation, timeline);
    top->addWidget(playBar);
    connect(play, &QPushButton::clicked, this, &AstroWindow::togglePlayback);
    connect(prev, &QPushButton::clicked, this, [this] { step(-1); });
    connect(next, &QPushButton::clicked, this, [this] { step(1); });
    auto *scrubPreview = new QTimer(scrub);
    scrubPreview->setSingleShot(true);
    scrubPreview->setInterval(16);
    connect(scrubPreview, &QTimer::timeout, this, [this] { refreshFrame(); });
    connect(scrub, &QSlider::sliderReleased, this, [this, scrubPreview] {
        if (scrubPreview->isActive()) {
            scrubPreview->stop();
            refreshFrame();
        }
        if (timer->isActive())
            timer->start();
    });
    connect(scrub, &QSlider::valueChanged, this, [this, scrubPreview](int n) {
        if (n < 0 || n >= int(playlist.size()))
            return;
        frameIndex = playlist[n];
        updatePlaybackLabel();
        setFrameView();
        if (scrub->isSliderDown()) {
            if (!scrubPreview->isActive())
                scrubPreview->start();
        } else {
            scrubPreview->stop();
            refreshFrame();
        }
    });
    connect(filter, &QComboBox::currentIndexChanged, this, [this] {
        rebuildPlaylist();
        updateState();
        refreshFrame();
    });
    connect(playbackOrder, &QComboBox::currentIndexChanged, this, [this] {
        frameList->resetFrames(data, alignment, graph->qualityOrder(), playbackOrder->currentIndex() == 1);
        rebuildPlaylist(true);
    });
    connect(fps, &QComboBox::currentIndexChanged, this, [this] {
        if (timer->isActive()) {
            stopPlayback();
            togglePlayback();
        }
    });
    connect(toggle, &QPushButton::clicked, this, [this] { toggleFrame(frameIndex); });
    auto *tabs = new QTabWidget;
    tabs->setDocumentMode(true);
    tabs->tabBar()->setDrawBase(false);
    graph = new FrameGraph(tabs);
    graph->setObjectName("frameGraph");
    tabs->addTab(graph, "质量与光度曲线");
    table = new QTableView;
    table->setObjectName("frameList");
    frameList = new FrameListModel(table);
    table->setModel(frameList);
    table->setAlternatingRowColors(true);
    table->setSelectionMode(QAbstractItemView::SingleSelection);
    table->setSelectionBehavior(QAbstractItemView::SelectRows);
    table->setEditTriggers(QAbstractItemView::NoEditTriggers);
    table->verticalHeader()->hide();
    table->horizontalHeader()->setSectionResizeMode(1, QHeaderView::Stretch);
    tabs->addTab(table, "帧列表与剔除");
    connect(table, &QTableView::clicked, this, [this](const QModelIndex &cell) {
        if (worker || !data || !cell.isValid())
            return;
        frameIndex = frameList->frameAt(cell.row());
        if (cell.column() == 4) {
            toggleFrame(frameIndex);
            return;
        }
        QSignalBlocker block(scrub);
        scrub->setValue(playlistPosition());
        setFrameView();
        updatePlaybackLabel();
        refreshFrame();
    });
    log = new QPlainTextEdit;
    log->setReadOnly(true);
    tabs->addTab(log, "运行日志");
    split->addWidget(preview);
    split->addWidget(tabs);
    split->setSizes({620, 162});
    split->setStretchFactor(0, 3);
}
astro::Settings AstroWindow::settings() const {
    astro::Settings o;
    o.mode = mode->currentIndex() == 1   ? astro::Mode::Lunar
             : mode->currentIndex() == 2 ? astro::Mode::Transit
                                         : astro::Mode::Planet;
    const bool decoded = loaded && !loaded->frames.empty() && loaded->frames[0].raw.channels() == 3;
    o.pattern =
        sensor->currentIndex() == 0 && !decoded ? pattern->currentData().toString().toStdString() : "";
    o.crop = crop->currentData().toInt();
    if (!o.crop)
        o.crop = cropCustom->value();
    o.apSize = ap->currentData().toInt();
    o.keep = keep->value() * .01;
    o.scale = scale->currentData().toDouble();
    int side = output->currentData().toInt();
    if (side < 0)
        side = outCustom->value();
    if (side > 0)
        o.outputSize = {side / 2 * 2, side / 2 * 2};
    else if (data && !data->frames.empty()) {
        const auto size = data->frames.front().raw.size();
        o.outputSize = astro::automaticOutputSize(size, o.scale);
    }
    o.kernel = kernel->currentIndex() ? "square" : "gaussian";
    o.kernelWidth = param->value();
    o.normalize = normalize->isChecked();
    o.qualityWeights = weighted->isChecked();
    o.correctColor = rgb->isChecked() && !o.pattern.empty();
    o.preserveDetail = o.mode == astro::Mode::Transit && detail->isChecked();
    o.smoothChroma = o.mode == astro::Mode::Transit && o.correctColor && chroma->isChecked();
    o.gridMode = static_cast<astro::GridMode>(gridSuppression->currentIndex());
    if (derot->currentIndex() != 0) {
        o.rotationMode = derot->currentIndex() == 1   ? astro::RotationMode::Auto
                         : derot->currentIndex() == 2 ? astro::RotationMode::Manual
                                                      : astro::RotationMode::AltAz;
        o.rotationRate = derot->currentIndex() == 1 ? automaticRate.value_or(0.) : rate->value();
        o.epochOffset = epoch->value();
    }
    return o;
}
void AstroWindow::modeChanged() {
    applying = true;
    const int m = mode->currentIndex();
    if (m == 1)
        crop->setCurrentIndex(0);
    keep->setValue(m == 1 ? 40 : m == 2 ? 100 : 50);
    derot->setCurrentIndex(m == 2 ? 0 : 1);
    param->setValue(kernel->currentIndex() ? (m == 2 ? .9 : .65) : (m == 2 ? .45 : .35));
    rate->setValue(0);
    epoch->setValue(0);
    applying = false;
    clearExtraction();
    refreshSelection();
    refreshFrame(true);
}
void AstroWindow::refreshSourceLabel() {
    if (!loaded)
        return;
    const bool rgb = loaded->frames.front().raw.channels() == 3;
    const auto cfa = QString::fromStdString(settings().pattern);
    const QString descriptor = rgb ? "RGB" : cfa.isEmpty() ? "Mono" : cfa;
    QString tooltip = path;
    if (!loaded->detectedPattern.empty())
        tooltip += "\n文件标记 " + QString::fromStdString(loaded->detectedPattern);
    sourceLabel->setToolTip(tooltip);
    sourceLabel->setText(QString("%1  (%2 帧，%3×%4，%5)")
                             .arg(QFileInfo(path).fileName())
                             .arg(loaded->frames.size())
                             .arg(loaded->sensor.width)
                             .arg(loaded->sensor.height)
                             .arg(descriptor));
}
void AstroWindow::cameraChanged() {
    if (applying)
        return;
    refreshSourceLabel();
    stopPlayback();
    frameBalance.reset();
    if (data) {
        const auto cfg = settings();
        const auto previous = data->scanPattern;
        if (!astro::updateScanPattern(*data, cfg)) {
            // Compact mono vs. Bayer detection uses different masks and sky levels.
            log->appendPlainText("彩色和单色使用不同的背景和遮罩，正在用已加载的素材重新扫描");
            clearExtraction();
            refreshSelection();
            refreshFrame(true);
            runExtract();
            return;
        }
        // Lunar registration uses green samples. When only R and B trade
        // places the two color fits must follow their original sensor sites.
        const bool swapRB = alignment && cfg.mode == astro::Mode::Lunar &&
                            !previous.empty() && !cfg.pattern.empty() && previous != cfg.pattern &&
                            previous.find('G') == cfg.pattern.find('G');
        if (swapRB) {
            std::swap(alignment->colorOffset[0], alignment->colorOffset[2]);
            std::swap(alignment->colorScale[0], alignment->colorScale[2]);
        } else if (previous != cfg.pattern) {
            clearAlignment();
        }
        if (previous != cfg.pattern) {
            clearResult();
            const QString message = swapRB ? "已互换红蓝通道，保留扫描与配准结果"
                                           : "已更新锐度评分，保留已扫描帧，可直接配准";
            status->setText(message);
            log->appendPlainText(message);
        }
    }
    refreshSelection();
    refreshFrame();
}
void AstroWindow::clearResult() {
    image.reset();
    balance = {1, 1, 1};
    psf->setText("BXT PSF 推荐 –");
    psf->setToolTip({});
    if (!alignment || view->currentIndex() == 0 || view->currentIndex() >= 3) {
        QSignalBlocker block(view);
        view->setCurrentIndex(alignment ? 1 : 2);
    }
}
void AstroWindow::applyRotationEstimate(const astro::RotationEstimate &estimate) {
    QSignalBlocker block(rate);
    automaticRate = estimate.usable ? estimate.rate : 0.;
    rotationWarning = estimate.usable ? QString{} : estimate.reason;
    rate->setValue(*automaticRate);
    log->appendPlainText(estimate.usable ? QString("%1，%2°/min，%3 秒内场旋 %4°")
                                               .arg(estimate.reason)
                                               .arg(estimate.rate, 0, 'f', 5)
                                               .arg(estimate.duration, 0, 'f', 2)
                                               .arg(estimate.total, 0, 'f', 4)
                                         : estimate.reason);
}
void AstroWindow::resetRotation() {
    automaticRate.reset();
    rotationWarning.clear();
    if (derot->currentIndex() == 1) {
        QSignalBlocker block(rate);
        rate->setValue(0);
    }
}
void AstroWindow::clearAlignment() {
    adviceTimer->stop();
    keepPending = kernelPending = manualKeep = false;
    resetRotation();
    alignment.reset();
    setAdviceText(kernelHint);
    setAdviceText(keepHint);
    alignedFrames.clear();
}
void AstroWindow::clearExtraction() {
    stopPlayback();
    clearAlignment();
    frameBalance.reset();
    data.reset();
    frameIndex = 0;
    clearResult();
}
void AstroWindow::updateState() {
    const bool idle = !worker;
    const bool hasSource = loaded && !loaded->frames.empty();
    const bool isRgb = hasSource && loaded->frames.front().raw.channels() == 3;
    const bool bayer = sensor->currentIndex() == 0 && !isRgb;
    const bool any = data && std::any_of(data->frames.begin(), data->frames.end(),
                                         [](const auto &f) { return f.included; });
    const bool lunar = mode->currentIndex() == 1, transit = mode->currentIndex() == 2;
    controls->setEnabled(idle || restartScan ||
                         (!stop && (activeJob == JobKind::Load || activeJob == JobKind::Scan)));
    for (auto *widget : idleOnly)
        widget->setEnabled(idle);
    const bool scanning = activeJob == JobKind::Scan && !stop;
    sensor->setEnabled((idle || (scanning && lunar)) && !isRgb);
    pattern->setEnabled((idle || scanning) && bayer);
    rgb->setEnabled(bayer);
    apRow->setVisible(lunar);
    cropCustom->setVisible(crop->currentData().toInt() == 0);
    outCustom->setVisible(output->currentData().toInt() == -1);
    angleBox->setVisible(derot->currentIndex() != 0);
    formulaBox->setVisible(derot->currentIndex() == 3);
    rate->setReadOnly(derot->currentIndex() == 1);
    rotationButton->setVisible(derot->currentIndex() == 1);
    rotationButton->setEnabled(any && alignment);
    chroma->setVisible(transit && bayer);
    gridLabel->setVisible(lunar && bayer);
    gridSuppression->setVisible(lunar && bayer);
    chroma->setEnabled(rgb->isChecked());
    detail->setVisible(transit);
    paramLabel->setText(kernel->currentIndex() ? "水滴 pixfrac" : "核半径 σ");
    if (closeSourceButton)
        closeSourceButton->setEnabled(idle && hasSource);
    extractButton->setEnabled(idle && hasSource);
    alignButton->setEnabled(any);
    drizzleButton->setEnabled(idle && any && alignment);
    keepButton->setEnabled(any && alignment);
    kernelButton->setEnabled(any && alignment);
    exportButton->setEnabled(idle && image);
    restoreButton->setEnabled(data != nullptr);
    playBar->setEnabled(idle && data);
    play->setEnabled(!playlist.empty());
    scrub->setEnabled(!playlist.empty());
    prev->setEnabled(!playlist.empty());
    next->setEnabled(!playlist.empty());
    cancel->setEnabled(!idle && !stop);
    auto *vm = qobject_cast<QStandardItemModel *>(view->model());
    for (int i : {0, 3, 4})
        vm->item(i)->setEnabled(bool(image));
    vm->item(1)->setEnabled(bool(alignment));
}
void AstroWindow::startJob(const QString &caption, Job job, JobKind kind, const QString &source) {
    if (worker || closing)
        return;
    adviceTimer->stop();
    stopPlayback();
    stop = false;
    activeJob = kind;
    const int originalMode = mode->currentIndex();
    const auto originalTarget = loadTarget;
    progress->setValue(0);
    status->setToolTip({});
    status->setText(caption);
    struct Outcome {
        Completion commit;
        QString error;
        bool cacheError = false;
    };
    auto result = std::make_shared<Outcome>();
    worker = QThread::create([this, task = std::move(job), result] {
        QElapsedTimer update;
        update.start();
        int last = -1;
        auto report = [this, &update, &last](int pct, const QString &message) {
            if (stop.load())
                throw std::runtime_error("操作已取消");
            // Poll cancellation on every callback, but don't queue thousands
            // of identical GUI updates on a long FITS recording.
            if (pct == last && update.elapsed() < 100)
                return;
            last = pct;
            update.restart();
            QMetaObject::invokeMethod(
                this,
                [this, pct, message] {
                    if (worker && !stop.load()) {
                        progress->setValue(std::clamp(pct, 0, 100));
                        status->setText(message);
                    }
                },
                Qt::QueuedConnection);
        };
        try {
            result->commit = task(report);
        } catch (const astro::FrameCacheError &e) {
            result->cacheError = true;
            result->error = QString::fromUtf8(e.what());
        } catch (const std::exception &e) {
            result->error = QString::fromUtf8(e.what());
        } catch (...) {
            result->error = "处理失败，发生未知错误";
        }
    });
    auto *running = worker;
    connect(running, &QThread::finished, this, [this, running, result, kind, originalMode, originalTarget, source] {
        running->wait();
        worker = nullptr;
        activeJob = JobKind::Other;
        running->deleteLater();
        if (closing) {
            close();
            return;
        }
        if (kind == JobKind::Grid && (stop.load() || !result->error.isEmpty())) {
            QSignalBlocker block(gridSuppression);
            gridSuppression->setCurrentIndex(int(resultSettings.gridMode));
        }
        const auto requestedTarget = loadTarget;
        if (kind == JobKind::Load) {
            if (cachePicker && (stop.load() || !result->error.isEmpty()))
                cachePicker->showCurrent(loaded ? loaded->cacheBytes : 0);
            QSignalBlocker block(mode);
            mode->setCurrentIndex(originalMode);
            if (stop.load() || !result->error.isEmpty())
                loadTarget = originalTarget;
        }
        if (stop.load()) {
            status->setText("已取消");
            progress->setValue(0);
            if (kind == JobKind::Scan && restartScan) {
                restartScan = false;
                if (originalMode != mode->currentIndex())
                    modeChanged();
                log->appendPlainText("已切换目标，自动按新模式扫描已加载的素材");
                runExtract();
            }
        } else if (kind == JobKind::Load && cachePicker && result->cacheError) {
            progress->setValue(0);
            status->setText("帧缓存不可用");
            log->appendPlainText(result->error);
            updateState();
            QMessageBox warning(QMessageBox::Warning, "帧缓存不可用", result->error, QMessageBox::Cancel, this);
            auto *retry = warning.addButton("更换目录并重试", QMessageBox::AcceptRole);
            warning.exec();
            if (warning.clickedButton() == retry && cachePicker->choose()) {
                openSource(source);
                loadTarget = requestedTarget;
            }
        } else if (!result->error.isEmpty())
            showError(result->error);
        else {
            progress->setValue(100);
            status->setText("完成");
            try {
                result->commit();
            } catch (const std::exception &e) {
                showError(QString::fromUtf8(e.what()));
            }
        }
        updateState();
    });
    updateState();
    worker->start();
}
void AstroWindow::showError(const QString &message) {
    status->setText("处理失败");
    log->appendPlainText(message);
    progress->setValue(0);
    QMessageBox::warning(this, "AstroDrizzle Studio", message);
}
#ifdef Q_OS_WIN
void AstroWindow::showEvent(QShowEvent *e) {
    QMainWindow::showEvent(e);
    if (QGuiApplication::platformName() == QStringLiteral("windows")) {
        const BOOL dark = TRUE;
        DwmSetWindowAttribute(reinterpret_cast<HWND>(winId()), DWMWA_USE_IMMERSIVE_DARK_MODE,
                              &dark, sizeof(dark));
    }
}
#endif

void AstroWindow::closeEvent(QCloseEvent *e) {
    if (worker) {
        closing = true;
        stop = true;
        status->setText("正在取消…");
        e->ignore();
    } else
        e->accept();
}
void AstroWindow::closeSource() {
    if (worker || !loaded)
        return;
    if (data && QMessageBox::question(this, "关闭当前素材",
                                     "关闭后会清除选帧、配准和重建结果。请先导出需要保留的结果。继续关闭？",
                                     QMessageBox::Yes | QMessageBox::Cancel, QMessageBox::Cancel) != QMessageBox::Yes)
        return;
    clearExtraction();
    loaded.reset();
    loadTarget.reset();
    path.clear();
    applying = true;
    if (sensor->count() > 2) {
        sensor->setCurrentIndex(0);
        sensor->removeItem(2);
    }
    crop->setItemText(0, "原分辨率 (传感器全画幅)");
    applying = false;
    sourceLabel->setText("未加载数据");
    sourceLabel->setToolTip({});
    refreshSelection();
    refreshFrame(true);
    cachePicker->showCurrent(0);
    progress->setValue(0);
    status->setToolTip({});
    status->setText("已关闭素材并释放缓存");
    log->appendPlainText(status->text());
}

void AstroWindow::openSource(const QString &file) {
    astro::FrameCacheOptions cache;
    cache.memoryLimit = frameMemoryLimit;
    if (cachePicker) {
        cache.directory = cachePicker->directory();
        cache.onSpill = [this](qint64 bytes, qint64 available) {
            QMetaObject::invokeMethod(this, [this, bytes, available] {
                if (activeJob == JobKind::Load && !stop)
                    cachePicker->showEstimate(bytes, available);
            }, Qt::QueuedConnection);
        };
    }
    startJob("正在加载数据…", [this, file, cache](const astro::Progress &report) -> Completion {
        std::shared_ptr<astro::Sequence> next;
        try {
            next = std::make_shared<astro::Sequence>(astro::load(file, report, &stop, cache));
        } catch (const astro::NoFitsFrames &) {
            const QDir dir(file);
            if (!QFileInfo(file).isDir() || dir.entryList({"*.avi", "*.ser"}, QDir::Files).isEmpty())
                throw;
            return [this, file] {
                const auto chosen = QFileDialog::getOpenFileName(this, "选择目录内的录像", file,
                                                                 "录像 (*.avi *.ser *.AVI *.SER)");
                if (!chosen.isEmpty()) {
                    lastVideo = file;
                    openSource(chosen);
                }
            };
        }
        if (next->frames.empty() || next->frames.front().raw.empty())
            throw std::runtime_error("未找到可用的帧");
        return [this, next, file] {
            clearExtraction();
            loaded = next;
            if (cachePicker)
                cachePicker->showCurrent(loaded->cacheBytes);
            path = file;
            const auto &f = next->frames.front();
            applying = true;
            if (f.raw.channels() == 3) {
                if (sensor->count() == 2)
                    sensor->addItem("彩色 RGB（已去马赛克）");
                sensor->setCurrentIndex(2);
            } else if (!next->detectedPattern.empty()) {
                const int i = pattern->findData(QString::fromStdString(next->detectedPattern));
                if (i >= 0) {
                    sensor->setCurrentIndex(0);
                    pattern->setCurrentIndex(i);
                }
            } else
                sensor->setCurrentIndex(QFileInfo(file).isDir() ? 0 : 1);
            if (f.raw.channels() != 3 && sensor->count() > 2)
                sensor->removeItem(2);
            crop->setItemText(0,
                              QString("原分辨率 (%1×%2)").arg(next->sensor.width).arg(next->sensor.height));
            applying = false;
            refreshSourceLabel();
            log->appendPlainText("已加载 " + file);
            if (!next->skippedFiles.isEmpty())
                log->appendPlainText(QString("已跳过 %1 个不兼容文件\n").arg(next->skippedFiles.size()) +
                                     next->skippedFiles.mid(0, 12).join('\n'));
            const int target = loadTarget.value_or(suggestedTarget(file, *next, mode->currentIndex()));
            loadTarget.reset();
            if (target != mode->currentIndex())
                mode->setCurrentIndex(target);
            else {
                refreshSelection();
                refreshFrame(true);
            }
        };
    }, JobKind::Load, file);
}
void AstroWindow::runExtract() {
    if (!loaded)
        return;
    const auto source = loaded;
    const auto cfg = settings();
    startJob("正在扫描并提取目标帧…", [this, source, cfg](const astro::Progress &progress) {
        auto d = std::make_shared<astro::Sequence>(*source);
        astro::extract(*d, cfg, progress);
        return [this, d] {
            // The GUI may have changed the CFA while the worker used its snapshot.
            if (!astro::updateScanPattern(*d, settings()))
                throw std::runtime_error("相机类型与扫描结果不匹配");
            clearExtraction();
            data = d;
            refreshSelection();
            refreshFrame(true);
            QMap<QString, int> rejected;
            for (const auto &f : data->frames)
                if (!f.included && !f.rejection.isEmpty())
                    ++rejected[f.rejection];
            for (auto it = rejected.cbegin(); it != rejected.cend(); ++it)
                log->appendPlainText(QString("自动剔除 %1 帧，%2").arg(it.value()).arg(it.key()));
            log->appendPlainText(QString("提取完成，共 %1 帧，画幅 %2×%3")
                                     .arg(data->frames.size())
                                     .arg(data->frames.front().raw.cols)
                                     .arg(data->frames.front().raw.rows));
        };
    }, JobKind::Scan);
}
void AstroWindow::runAlign() {
    if (!data)
        return;
    const auto d = data;
    const auto cfg = settings();
    startJob("正在进行亚像素配准与质量分析…", [this, d, cfg](const astro::Progress &report) {
        auto a = std::make_shared<astro::Alignment>(astro::align(*d, cfg, report));
        return [this, a, d] {
            clearAlignment();
            alignment = a;
            if (a->automaticRotation)
                applyRotationEstimate(*a->automaticRotation);
            clearResult();
            for (const auto &f : d->frames)
                alignedFrames.push_back(f.included);
            {
                QSignalBlocker block(view);
                view->setCurrentIndex(1);
            }
            QString summary = QString("配准完成，参考帧 #%1").arg(a->reference + 1);
            if (a->apSize > 0)
                summary += QString("，AP 区块 %1×%1 px，共 %2 个").arg(a->apSize).arg(a->aps.size());
            if (!a->lunarRotation.empty())
                summary += "，已按场旋预定位 AP";
            log->appendPlainText(summary);
            if (!settings().pattern.empty()) {
                const auto &red = a->colorOffset[0], &blue = a->colorOffset[2];
                log->appendPlainText(QString("RGB 位移（2× px）  R=(%1, %2)，B=(%3, %4)")
                                         .arg(2 * red.x, 0, 'f', 3)
                                         .arg(2 * red.y, 0, 'f', 3)
                                         .arg(2 * blue.x, 0, 'f', 3)
                                         .arg(2 * blue.y, 0, 'f', 3));
                if (!a->aps.empty())
                    log->appendPlainText(QString("相对 G 的倍率差  R=%1%，B=%2%")
                                             .arg(100 * (a->colorScale[0] - 1), 0, 'f', 4)
                                             .arg(100 * (a->colorScale[2] - 1), 0, 'f', 4));
            }
            refreshSelection();
            refreshFrame(true);
            scheduleAdvice(true);
            requestAdvice(Advice::Pending);
        };
    });
}
void AstroWindow::scheduleAdvice(bool inputsChanged) {
    adviceTimer->stop();
    if (applying || !alignment || worker)
        return;
    if (!graph->includedCount()) {
        keepPending = kernelPending = false;
        setAdviceText(kernelHint);
        setAdviceText(keepHint, "没有有效帧，请先恢复帧。");
        return;
    }
    // A manual percentage only affects the kernel. Changes to sampling or
    // frame membership invalidate both estimates, even before the timer fires.
    if (inputsChanged) {
        keepPending = autoKeep->isChecked() && !manualKeep;
        setAdviceText(keepHint, keepPending ? QStringLiteral("保留比例待更新") : QString{});
    }
    setAdviceText(kernelHint);
    kernelPending = autoKernel->isChecked();
    if (keepPending || kernelPending || (derot->currentIndex() == 1 && !automaticRate))
        adviceTimer->start(250);
}
void AstroWindow::requestAdvice(Advice action) {
    if (!data || !alignment || worker || !graph->includedCount())
        return;
    const bool autoRotation = derot->currentIndex() == 1 && (!automaticRate || action == Advice::Rotation);
    const bool adjustKeep = action == Advice::Keep || keepPending ||
                            (autoRotation && autoKeep->isChecked() && !manualKeep);
    const bool recommendWidth = action == Advice::Kernel ||
                                (autoKernel->isChecked() && (kernelPending || adjustKeep || autoRotation));
    const bool rebuild = action == Advice::Rebuild;
    if (!autoRotation && !adjustKeep && !recommendWidth) {
        if (rebuild)
            runDrizzle();
        return;
    }
    const auto d = data;
    const auto a = alignment;
    auto cfg = settings();
    startJob("正在计算配准参数…", [this, d, a, cfg, adjustKeep, autoRotation, rebuild,
                                   recommendWidth](const astro::Progress &report) mutable {
        cfg.cancelled = [this] { return stop.load(); };
        std::optional<astro::RotationEstimate> r;
        std::optional<astro::KeepAdvice> k;
        std::optional<astro::KernelAdvice> width;
        if (autoRotation) {
            r = astro::estimateRotation(*d, *a, cfg, report);
            cfg.rotationRate = r->usable ? r->rate : 0.;
        }
        if (adjustKeep) {
            k = astro::recommendKeep(*d, *a, cfg, report);
            cfg.keep = k->percent * .01;
        }
        if (recommendWidth)
            width = astro::recommendKernel(*d, *a, cfg, report);
        return [this, k, r, width, rebuild] {
            applying = true;
            if (r)
                applyRotationEstimate(*r);
            if (k) {
                keepPending = manualKeep = false;
                keep->setValue(k->percent);
                setAdviceText(keepHint, k->reason);
                if (!width)
                    setAdviceText(kernelHint);
            }
            if (width) {
                kernelPending = false;
                param->setValue(width->width);
                setAdviceText(kernelHint, width->reason);
            }
            applying = false;
            const auto applied = settings();
            if (k)
                log->appendPlainText(QString("%1，倍率 %2×，场旋 %3°/min，%4 核参数 %5")
                                         .arg(k->reason)
                                         .arg(applied.scale)
                                         .arg(applied.rotationRate, 0, 'f', 5)
                                         .arg(kernel->currentIndex() ? "方形" : "高斯")
                                         .arg(applied.kernelWidth, 0, 'f', 2));
            // Only these three fields can be changed by the advice job.
            if (!image || applied.keep != resultSettings.keep ||
                applied.kernelWidth != resultSettings.kernelWidth || applied.rotationRate != resultSettings.rotationRate) {
                clearResult();
                refreshSelection(false);
                refreshFrame();
            }
            // Only a successful recommendation can continue an immediate rebuild.
            if (rebuild)
                runDrizzle();
        };
    });
}
void AstroWindow::showResult(const std::shared_ptr<astro::Image> &out, const astro::Settings &cfg,
                             const std::optional<std::array<double, 3>> &wb, bool resetView) {
    image = out;
    balance = wb.value_or(frameBalance.value_or(std::array<double, 3>{1, 1, 1}));
    resultSettings = cfg;
    if (out->fwhm > 0) {
        const bool theory = out->fwhmMethod == "theoretical";
        psf->setText(QString("BXT PSF %1 %2 px")
                         .arg(theory ? "下限 ≥" : "推荐 ≈")
                         .arg(out->fwhm, 0, 'f', 1));
        psf->setToolTip(out->fwhmDetail);
    }
    if (!out->gridInfo.isEmpty()) {
        log->appendPlainText(out->gridInfo);
        if (cfg.gridMode == astro::GridMode::Auto && out->gridTiles > 0)
            log->appendPlainText(QString("有效区域 %1，彩纹 %2，明暗棋盘纹 %3，检测与处理 %4 s")
                                     .arg(out->gridTiles)
                                     .arg(out->colorTiles)
                                     .arg(out->checkerTiles)
                                     .arg(out->gridSeconds, 0, 'f', 2));
    }
    if (out->fwhm > 0)
        log->appendPlainText(psf->text() + "  " + out->fwhmDetail);
    if (resetView) {
        QSignalBlocker block(view);
        view->setCurrentIndex(0);
    }
    refreshFrame(resetView);
}

void AstroWindow::updateGrid() {
    if (applying || !image)
        return;
    if (image->unfiltered.empty()) {
        clearResult();
        updateState();
        refreshFrame();
        status->setText("未缓存原始投影，请重新执行 Drizzle");
        return;
    }
    // Every other projection input invalidates image. Reuse exactly that
    // result's settings, including the resolved AP size and rotation.
    const auto previous = image;
    auto cfg = resultSettings;
    cfg.gridMode = static_cast<astro::GridMode>(gridSuppression->currentIndex());
    startJob("正在更新格纹抑制…", [this, previous, cfg](const astro::Progress &report) {
        QElapsedTimer elapsed;
        elapsed.start();
        auto out = std::make_shared<astro::Image>(astro::reprocessGrid(*previous, cfg, report));
        auto wb = previewBalance(out->planes);
        return [this, out, cfg, wb, elapsed] {
            showResult(out, cfg, wb, false);
            log->appendPlainText(QString("已复用原始投影，更新格纹与预览 %1 s")
                                     .arg(elapsed.elapsed() / 1000., 0, 'f', 2));
        };
    }, JobKind::Grid);
}

void AstroWindow::runDrizzle() {
    if (!data || !alignment)
        return;
    const auto d = data;
    const auto a = alignment;
    auto cfg = settings();
    if (cfg.mode == astro::Mode::Lunar) {
        cfg.apSize = a->apSize;
        cfg.gridCacheBytes = gridCacheBudget();
    }
    QElapsedTimer elapsed;
    elapsed.start();
    startJob("正在执行 Drizzle 投影重建…", [this, d, a, cfg, elapsed](const astro::Progress &report) {
        auto plan = astro::select(*d, *a, cfg, report);
        const auto selectedMs = elapsed.elapsed();
        auto out = std::make_shared<astro::Image>(astro::project(*d, *a, plan, cfg, report));
        const auto projectedMs = elapsed.elapsed();
        if (out->planes.empty())
            throw std::runtime_error("重建结果为空");
        auto wb = previewBalance(out->planes);
        return [this, out, wb, cfg, elapsed, selectedMs, projectedMs] {
            log->appendPlainText(QString("重建完成，保留 %1%，共参与 %2 帧，%3×%4，倍率 %5×")
                                     .arg(qRound(cfg.keep * 100))
                                     .arg(out->used)
                                     .arg(out->planes[0].cols)
                                     .arg(out->planes[0].rows)
                                     .arg(cfg.scale));
            if (out->bayerRecentered)
                log->appendPlainText("高斯核投影已校正红、蓝通道的采样中心偏移");
            QStringList coverage;
            for (size_t c = 0; c < out->coverageStats.size(); ++c) {
                const auto &stats = out->coverageStats[c];
                const auto name =
                    out->coverageStats.size() == 1 ? QString("Mono") : QString("RGB").mid(c, 1);
                coverage << QString("%1  最低权重 %2，CV %3，空洞 %4")
                                .arg(name)
                                .arg(stats.min, 0, 'f', 2)
                                .arg(stats.cv, 0, 'f', 3)
                                .arg(stats.zeros);
            }
            if (!coverage.isEmpty())
                log->appendPlainText(coverage.join(" | "));
            if (out->detailFrames)
                log->appendPlainText(QString("已融合 %1 张清晰帧的亮度细节。").arg(out->detailFrames));
            showResult(out, cfg, wb, true);
            log->appendPlainText(QString("选帧 %1 s，重建与质量测量 %2 s，显示预览 %3 s")
                                     .arg(selectedMs / 1000., 0, 'f', 2)
                                     .arg((projectedMs - selectedMs) / 1000., 0, 'f', 2)
                                     .arg((elapsed.elapsed() - projectedMs) / 1000., 0, 'f', 2));
        };
    });
}

void AstroWindow::refreshSelection(bool tableChanged) {
    if (tableChanged) {
        graph->setData(data.get(), alignment.get());
        frameList->resetFrames(data, alignment, graph->qualityOrder(), playbackOrder->currentIndex() == 1);
        rotationMidpoint = graph->includedCount() ? astro::rotationMidpoint(*data) : 0;
    }
    const QFontMetricsF metrics(keepLabel->font(), keepLabel);
    const QChar digit = widestDigit(metrics);
    const QString frames(QString::number(graph->includedCount()).size(), digit);
    keepLabel->setFixedWidth(qCeil(metrics.horizontalAdvance(keepFormat.arg(QString(3, digit), frames))));
    previewKeep(keep->value());
    rebuildPlaylist();
    updateState();
}
void AstroWindow::previewKeep(int percent) {
    const int count = graph->includedCount();
    const int selected = astro::retainedFrameCount(count, percent / 100.);
    keepLabel->setText(keepFormat.arg(percent).arg(selected));
    graph->setKeep(percent);
}
int AstroWindow::playlistPosition() const {
    const auto pos = std::lower_bound(playlist.begin(), playlist.end(), frameIndex, [this](int a, int b) {
        return frameList->rowForFrame(a) < frameList->rowForFrame(b);
    });
    return pos == playlist.end() ? 0 : int(pos - playlist.begin());
}
void AstroWindow::rebuildPlaylist(bool keepCurrent) {
    playlist.clear();
    const int limit = astro::retainedFrameCount(graph->includedCount(), keep->value() / 100.);
    for (int row = 0; row < frameList->rowCount(); ++row) {
        const int k = frameList->frameAt(row);
        const int rank = graph->rankOf(k);
        if (filter->currentIndex() == 2 || (rank >= 0 && (filter->currentIndex() != 1 || rank < limit)))
            playlist.push_back(k);
    }
    QSignalBlocker block(scrub);
    scrub->setRange(0, std::max(0, int(playlist.size()) - 1));
    // Reserve the recording's full digit count at import. Changing the width
    // as extraction finishes can wrap the toolbar during the first play tick.
    playLabel->setFixedWidth(frameCounterWidth(*playLabel, loaded ? loaded->frames.size() : 0));
    if (playlist.empty())
        stopPlayback();
    else {
        const int pos = playlistPosition();
        if (!keepCurrent)
            frameIndex = playlist[pos];
        scrub->setValue(pos);
    }
    updatePlaybackLabel();
}
void AstroWindow::updatePlaybackLabel() {
    graph->setCurrentFrame(data ? frameIndex : -1);
    if (!data) {
        playLabel->setText("未提取帧");
        return;
    }
    const int row = frameList->rowForFrame(frameIndex);
    if (row != table->currentIndex().row())
        table->setCurrentIndex(frameList->index(row, 0));
    const int i = scrub->value();
    const auto pos = i < int(playlist.size()) && playlist[i] == frameIndex ? QString::number(i + 1)
                                                                         : QStringLiteral("-");
    const bool included = data->frames[frameIndex].included;
    playLabel->setText(frameCounterFormat
                           .arg(pos)
                           .arg(playlist.size())
                           .arg(frameIndex + 1)
                           .arg(included ? "✓" : "✗"));
    toggle->setText(included ? "剔除当前帧" : "恢复当前帧");
}
void AstroWindow::setFrameView() {
    if (view->currentIndex() == 0 || view->currentIndex() == 4) {
        QSignalBlocker block(view);
        view->setCurrentIndex(alignment ? 1 : 2);
    }
}
void AstroWindow::stopPlayback() {
    timer->stop();
    if (play)
        play->setText("▶ 播放");
}
void AstroWindow::togglePlayback() {
    if (timer->isActive()) {
        stopPlayback();
        return;
    }
    if (playlist.empty() || worker)
        return;
    static constexpr int intervals[] = {200, 100, 67, 40};
    setFrameView();
    refreshFrame();
    timer->start(intervals[fps->currentIndex()]);
    play->setText("⏸ 暂停");
}
void AstroWindow::step(int delta) {
    if (playlist.empty() || worker)
        return;
    const int n = int(playlist.size());
    // A click on a filtered-out row previews it with the slider parked at the next playable row.
    const int here = scrub->value();
    if (delta > 0 && playlist[here] != frameIndex)
        --delta;
    const int index = (here + delta + n) % n;
    setFrameView();
    if (index == here) {
        frameIndex = playlist[index];
        updatePlaybackLabel();
        refreshFrame();
    } else
        scrub->setValue(index);
}
void AstroWindow::toggleFrame(int i) {
    if (!data || worker || i < 0 || i >= int(data->frames.size()))
        return;
    auto &f = data->frames[i];
    f.included = !f.included;
    if (f.included && alignment && !alignedFrames.at(i)) {
        clearAlignment();
        status->setText("已恢复尚未配准的帧，请重新配准");
    } else if (alignment) {
        resetRotation();
        setAdviceText(keepHint);
        setAdviceText(kernelHint);
    }
    clearResult();
    refreshSelection();
    refreshFrame();
    scheduleAdvice(true);
}
void AstroWindow::restoreAll() {
    if (!data || worker)
        return;
    bool invalidate = false, changed = false;
    for (size_t i = 0; i < data->frames.size(); i++) {
        changed |= !data->frames[i].included;
        invalidate |= alignment && !alignedFrames.at(i);
        data->frames[i].included = true;
    }
    if (!changed)
        return;
    if (invalidate) {
        clearAlignment();
        status->setText("已恢复尚未配准的帧，请重新配准");
    } else if (alignment) {
        resetRotation();
        setAdviceText(keepHint);
        setAdviceText(kernelHint);
    }
    clearResult();
    refreshSelection();
    refreshFrame();
    scheduleAdvice(true);
}
void AstroWindow::keyPressEvent(QKeyEvent *event) {
    if (worker && event->key() == Qt::Key_Escape && event->modifiers() == Qt::NoModifier) {
        cancel->click();
        event->accept();
        return;
    }
    if (worker || !data || event->modifiers() != Qt::NoModifier) {
        QMainWindow::keyPressEvent(event);
        return;
    }
    switch (event->key()) {
    case Qt::Key_Space:
        togglePlayback();
        break;
    case Qt::Key_Left:
        step(-1);
        break;
    case Qt::Key_Right:
        step(1);
        break;
    case Qt::Key_X: {
        int k = frameIndex;
        if (table->hasFocus() && table->currentIndex().isValid())
            k = frameList->frameAt(table->currentIndex().row());
        toggleFrame(k);
        break;
    }
    default:
        QMainWindow::keyPressEvent(event);
        return;
    }
    event->accept();
}
void AstroWindow::refreshFrame(bool reset) {
    if (!canvas || applying)
        return;
    if (!loaded) {
        angleLabel->hide();
        canvas->showImage({}, {}, true, false);
        return;
    }
    try {
        const int index = view->currentIndex();
        const bool aligned = data && alignment && (index == 1 || index == 3) && alignedFrames.at(frameIndex);
        const bool showRotation = aligned && derot->currentIndex() != 0 && graph->includedCount();
        angleLabel->setVisible(showRotation);
        auto wb = whiteBalance->isChecked() ? balance : std::array<double, 3>{1, 1, 1};
        std::vector<cv::Mat> linear;
        std::vector<std::pair<QRectF, bool>> boxes;
        QImage display;
        bool cross = false;
        if (index == 0 && image)
            linear = image->planes;
        else if (index == 4 && image) {
            linear = image->weights;
            display = weightPreview(linear);
        } else {
            const auto &ds = data ? *data : *loaded;
            const int k = data ? frameIndex : 0;
            const auto &f = ds.frames.at(k);
            const auto cfg = settings();
            const double angle = showRotation ? cfg.correctionDegrees(f.seconds, rotationMidpoint) : 0.;
            if (showRotation) {
                const bool unavailable = derot->currentIndex() == 1 && !rotationWarning.isEmpty();
                angleLabel->setToolTip(unavailable ? rotationWarning
                                                   : QStringLiteral("相对有效帧时间中点的校正角，包含手动偏移。"));
                if (derot->currentIndex() == 1 && !automaticRate)
                    angleLabel->setText("场旋待测");
                else if (unavailable)
                    angleLabel->setText(angle == 0 ? QStringLiteral("未测得场旋")
                                                   : QString("仅偏移 %1°").arg(angle, 0, 'f', 2));
                else
                    angleLabel->setText(QString("当前帧消旋 %1°").arg(angle, 0, 'f', 4));
            }
            if (!data && cfg.mode == astro::Mode::Planet && (f.raw.rows > 320 || f.raw.cols > 320)) {
                auto region = astro::planetPreview(f, ds.rawMax);
                auto cropFrame = f;
                cropFrame.raw = f.raw(region);
                cropFrame.origin += astro::Point(region.x, region.y);
                linear = framePreview(cropFrame, cfg, ds.rawMax, nullptr);
            } else {
                linear = framePreview(f, cfg, ds.rawMax, aligned ? &alignment->shifts.at(k) : nullptr, angle);
            }
            // Keep the same gains during playback. A blank frame must not lock in unity gains.
            // Both halves of comparison use the reconstructed image's balance.
            if (whiteBalance->isChecked() && index != 3 && linear.size() == 3) {
                if (!frameBalance)
                    frameBalance = previewBalance(linear);
                wb = frameBalance.value_or(wb);
            }
            cross = aligned && index == 1;
            if (data && alignment && apOverlay->isChecked() && (index == 1 || index == 2)) {
                const int side = alignment->apSize;
                const auto shift = aligned ? astro::Point{}
                                           : alignment->shifts.at(k) - f.origin -
                                                 astro::Point(f.raw.cols * .5, f.raw.rows * .5);
                for (const auto &item : alignment->aps)
                    if (item.textured || alignment->aps.size() <= 300) {
                        const auto c = item.center + shift;
                        boxes.emplace_back(QRectF(c.x - side * .5, c.y - side * .5, side, side),
                                           item.textured);
                    }
            }
            if (index == 3 && image) {
                auto single = stretchPreview(linear, stretch->currentIndex(), wb);
                linear.clear();
                canvas->showComparison(std::move(single), image, resultSettings.scale,
                                       stretch->currentIndex(), wb, reset);
                return;
            }
        }
        if (display.isNull())
            display = stretchPreview(linear, stretch->currentIndex(), wb);
        canvas->showImage(std::move(display), std::move(linear), reset, cross, std::move(boxes));
    } catch (const std::exception &e) {
        status->setText(QString("预览失败：%1").arg(QString::fromUtf8(e.what())));
    }
}

void AstroWindow::exportImage() {
    if (!image || worker)
        return;
    const auto file = chooseExportPath(this, path, *image, resultSettings);
    if (file.isEmpty())
        return;
    const auto result = image;
    const auto wb = whiteBalance->isChecked() ? balance : std::array<double, 3>{1, 1, 1};
    const auto display = displayOptions(stretch->currentIndex(), wb);
    const auto cfg = resultSettings;
    startJob("正在导出结果…", [this, result, file, display, cfg](const astro::Progress &report) {
        astro::saveImage(file, *result, cfg, display, report);
        return [this, file] {
            rememberExportDirectory(file);
            const auto message = "已导出 " + QDir::toNativeSeparators(file);
            log->appendPlainText(message);
            status->setToolTip(message);
            status->setText(status->fontMetrics().elidedText(message, Qt::ElideMiddle, status->width()));
        };
    });
}
