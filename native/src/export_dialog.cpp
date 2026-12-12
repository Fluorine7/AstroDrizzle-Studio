#include "export_dialog.hpp"
#include <QtWidgets>

namespace {
const QString directoryKey = QStringLiteral("export/lastDirectory");

QString initialDirectory(const QFileInfo &source) {
    const QFileInfo last(QSettings().value(directoryKey).toString());
    if (last.isAbsolute() && last.isDir() && last.isWritable())
        return last.absoluteFilePath();
    // Keep results alongside the FITS folder, out of the input frame list.
    return source.absolutePath();
}

QString suggestedName(const QFileInfo &source, const astro::Image &image, const astro::Settings &s) {
    const auto name = source.isDir() ? source.fileName() : source.completeBaseName();
    auto base = QString("%1_%2x_%3_%4%5_P%6_N%7")
                    .arg(name.isEmpty() ? "AstroDrizzle" : name)
                    .arg(s.scale, 0, 'f', 1)
                    .arg(image.planes.size() == 1 ? "MonoDrizzle"
                         : s.pattern.empty()       ? "RGBDrizzle"
                                                   : "BayerDrizzle")
                    .arg(s.kernel == "gaussian" ? "gauss" : "sq")
                    .arg(qRound(s.kernelWidth * 100), 3, 10, QChar('0'))
                    .arg(qRound(s.keep * 100))
                    .arg(image.used);
    if (image.detailFrames)
        base += "_Detail";
    return base;
}

class ExportDialog final : public QFileDialog {
  public:
    ExportDialog(QWidget *parent, const QFileInfo &source, const QString &name) : QFileDialog(parent) {
        // Own the path preview and the only overwrite prompt on both platforms.
        setOptions(DontUseNativeDialog | DontConfirmOverwrite);
        setAcceptMode(AcceptSave);
        setFileMode(AnyFile);
        setWindowTitle("导出结果文件");
        setLabelText(LookIn, "保存到");
        setLabelText(FileName, "文件名");
        setLabelText(FileType, "格式");
        setLabelText(Accept, "保存");
        setLabelText(Reject, "取消");
        setNameFilters({"32-bit 线性 FITS (*.fit *.fits *.fts)", "16-bit 线性 TIFF (*.tif *.tiff)",
                        "拉伸预览 PNG (*.png)"});
        setDirectory(initialDirectory(source));
        selectFile(name + ".fit");
        auto folders = sidebarUrls();
        for (auto location : {QStandardPaths::DesktopLocation, QStandardPaths::DownloadLocation,
                              QStandardPaths::DocumentsLocation, QStandardPaths::PicturesLocation}) {
            const auto path = QStandardPaths::writableLocation(location);
            if (QFileInfo(path).isDir() && !folders.contains(QUrl::fromLocalFile(path)))
                folders.append(QUrl::fromLocalFile(path));
        }
        setSidebarUrls(folders);

        // Leave room to distinguish long acquisition names from their processing suffixes.
        const auto available = screen()->availableGeometry().size();
        resize(QSize(940, 540).boundedTo(available - QSize(64, 80)));
        // QFileDialog restores its own header state when shown.
        QTimer::singleShot(0, this, [this] {
            if (auto *files = findChild<QTreeView *>()) {
                files->header()->setStretchLastSection(false);
                files->header()->setSectionResizeMode(QHeaderView::Interactive);
                files->header()->setSectionResizeMode(0, QHeaderView::Stretch);
                files->setColumnWidth(1, 94);
                files->setColumnHidden(2, true);
                files->setColumnWidth(3, 158);
            }
        });

        auto *action = new QLabel(this);
        auto *preview = new QPlainTextEdit(this);
        preview->setObjectName("exportDestination");
        preview->setReadOnly(true);
        preview->ensurePolished();
        preview->setFixedHeight(3 * preview->fontMetrics().lineSpacing() + 12);
        auto *grid = qobject_cast<QGridLayout *>(layout());
        if (grid) {
            const int row = grid->rowCount();
            grid->addWidget(action, row, 0);
            grid->addWidget(preview, row, 1, 1, -1);
        } else {
            layout()->addWidget(action);
            layout()->addWidget(preview);
        }
        const auto updatePath = [this, action, preview] {
            const QString file = destination();
            action->setText(file.isEmpty() ? "保存路径" : QFileInfo::exists(file) ? "将覆盖" : "新文件");
            preview->setPlainText(QDir::toNativeSeparators(file));
        };
        for (auto *box : findChildren<QComboBox *>()) {
            box->installEventFilter(this);
            connect(box, &QComboBox::currentTextChanged, this, updatePath);
        }
        for (auto *edit : findChildren<QLineEdit *>())
            connect(edit, &QLineEdit::textChanged, this, updatePath);
        connect(this, &QFileDialog::directoryEntered, this, updatePath);
        connect(this, &QFileDialog::currentChanged, this, updatePath);
        connect(this, &QFileDialog::filterSelected, this, updatePath);
        updatePath();
    }

    QString destination() const {
        QString file = selectedFiles().value(0);
        if (file.isEmpty() || QFileInfo(file).isDir())
            return {};
        const QString ext = QFileInfo(file).suffix().toLower();
        const QStringList allowed{"fit", "fits", "fts", "tif", "tiff", "png"};
        if (!allowed.contains(ext)) {
            const auto filter = selectedNameFilter();
            file += filter.contains("*.tif") ? ".tif" : filter.contains("*.png") ? ".png" : ".fit";
        }
        return QFileInfo(file).absoluteFilePath();
    }

  protected:
    bool eventFilter(QObject *obj, QEvent *event) override {
        if (event->type() == QEvent::Wheel && qobject_cast<QComboBox *>(obj)) {
            event->ignore();
            return true;
        }
        return QFileDialog::eventFilter(obj, event);
    }
};
} // namespace

QString chooseExportPath(QWidget *parent, const QString &sourcePath, const astro::Image &image,
                         const astro::Settings &settings) {
    const QFileInfo source(QDir::cleanPath(sourcePath));
    ExportDialog dialog(parent, source, suggestedName(source, image, settings));
    if (dialog.exec() != QDialog::Accepted)
        return {};
    const auto file = dialog.destination();
    if (!file.isEmpty() && QFileInfo::exists(file)) {
        QMessageBox prompt(QMessageBox::Warning, "覆盖确认", "文件已存在，是否覆盖？",
                           QMessageBox::Save | QMessageBox::Cancel, parent);
        prompt.setTextFormat(Qt::PlainText);
        prompt.setTextInteractionFlags(Qt::TextSelectableByMouse | Qt::TextSelectableByKeyboard);
        prompt.setInformativeText(QDir::toNativeSeparators(file));
        prompt.button(QMessageBox::Save)->setText("覆盖");
        prompt.button(QMessageBox::Cancel)->setText("取消");
        prompt.setDefaultButton(QMessageBox::Cancel);
        if (prompt.exec() != QMessageBox::Save)
            return {};
    }
    return file;
}

void rememberExportDirectory(const QString &savedFile) {
    QSettings().setValue(directoryKey, QFileInfo(savedFile).absolutePath());
}
