#include "frame_cache_picker.hpp"
#include "image_io.hpp"
#include <QDir>
#include <QFileDialog>
#include <QHBoxLayout>
#include <QLabel>
#include <QLineEdit>
#include <QMessageBox>
#include <QPushButton>
#include <QSettings>
#include <QTemporaryFile>
#include <QVBoxLayout>

namespace {
const QString cacheKey = QStringLiteral("import/frameCacheDirectory");

QString capacity(qint64 bytes) {
    if (bytes < 0)
        return QStringLiteral("空间未知");
    return QStringLiteral("可用 %1 GiB").arg(bytes / double(1LL << 30), 0, 'f', 1);
}
} // namespace

FrameCachePicker::FrameCachePicker(QWidget *parent) : QWidget(parent) {
    setObjectName("frameCachePicker");
    auto *column = new QVBoxLayout(this);
    column->setContentsMargins(0, 0, 0, 0);
    column->setSpacing(4);
    auto *layout = new QHBoxLayout;
    column->addLayout(layout);
    layout->setSpacing(6);
    display = new QLineEdit;
    display->setReadOnly(true);
    display->setAccessibleName(tr("帧缓存路径"));
    display->setSizePolicy(QSizePolicy::Ignored, QSizePolicy::Fixed);
    layout->addWidget(display, 1);
    auto *browse = new QPushButton(tr("选择…"));
    browse->setAccessibleName(tr("选择帧缓存文件夹"));
    reset = new QPushButton(tr("恢复默认"));
    layout->addWidget(browse);
    layout->addWidget(reset);
    space = new QLabel;
    space->setObjectName("cacheCapacity");
    space->setProperty("role", "hint");
    space->setWordWrap(true);
    space->setSizePolicy(QSizePolicy::Ignored, QSizePolicy::Preferred);
    column->addWidget(space);
    selected = QSettings().value(cacheKey).toString();
    refresh();
    connect(browse, &QPushButton::clicked, this, &FrameCachePicker::choose);
    connect(reset, &QPushButton::clicked, this, [this] { save({}); });
}

bool FrameCachePicker::choose() {
    const QString start = !selected.isEmpty() && QDir(selected).exists() ? selected : QDir::tempPath();
    const auto path = QFileDialog::getExistingDirectory(this, tr("选择帧缓存文件夹"), start);
    if (path.isEmpty())
        return false;
    QTemporaryFile probe(QDir(path).filePath("astrodrizzle-test-XXXXXX.tmp"));
    if (!probe.open() || probe.write("x", 1) != 1 || !probe.flush()) {
        QMessageBox::warning(this, tr("无法使用缓存路径"),
                             tr("无法写入 %1。请选择其他文件夹。\n%2")
                                 .arg(QDir::toNativeSeparators(path), probe.errorString()));
        return false;
    }
    if (astro::frameCacheAvailable(path) < 0) {
        QMessageBox::warning(this, tr("无法使用缓存路径"), tr("无法确认磁盘可用空间，请选择其他文件夹。"));
        return false;
    }
    save(QDir::cleanPath(path));
    return true;
}

void FrameCachePicker::save(const QString &path) {
    QSettings settings;
    if (path.isEmpty())
        settings.remove(cacheKey);
    else
        settings.setValue(cacheKey, path);
    settings.sync();
    selected = path;
    refresh();
    if (settings.status() != QSettings::NoError)
        QMessageBox::warning(this, tr("缓存路径"), tr("新路径已生效，但无法保存到用户设置。重启后请重新检查。"));
}

void FrameCachePicker::showEstimate(qint64 bytes, qint64 available) {
    space->setText(tr("%1 · 预计缓存 %2 MiB").arg(capacity(available)).arg(1 + (bytes - 1) / (1LL << 20)));
}

void FrameCachePicker::showCurrent(qint64 bytes) {
    currentBytes = bytes;
    const auto free = capacity(astro::frameCacheAvailable(selected));
    space->setText(bytes ? tr("%1 · 当前素材缓存 %2 MiB").arg(free).arg(1 + (bytes - 1) / (1LL << 20))
                         : tr("%1 · 预留 %2 MiB").arg(free).arg(astro::frameCacheReserve >> 20));
}

void FrameCachePicker::refresh() {
    const bool system = selected.isEmpty();
    const QString path = QDir::toNativeSeparators(system ? QDir::tempPath() : selected);
    display->setText(system ? tr("系统默认") : path);
    display->setCursorPosition(0);
    setToolTip(tr("帧缓存目录为 %1\n更改后从下次载入生效，不移动已打开的缓存，也不改变导出目录。").arg(path));
    reset->setEnabled(!system);
    showCurrent(currentBytes);
}
