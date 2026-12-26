#include "window.hpp"
#include "export_dialog.hpp"
#include "frame_cache_picker.hpp"
#include <QtEndian>
#include <QtWidgets>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#ifdef Q_OS_WIN
#include <qt_windows.h>
#include <dwmapi.h>
#endif

namespace {
void require(bool condition, const char *message) {
    if (!condition)
        throw std::runtime_error(message);
}
template <class T> T *labeled(QWidget &parent, const QString &caption) {
    for (auto *child : parent.findChildren<T *>())
        if (child->text() == caption)
            return child;
    throw std::runtime_error(("Missing widget " + caption).toStdString());
}
QComboBox *choice(QWidget &parent, const QString &label) {
    for (auto *box : parent.findChildren<QComboBox *>())
        if (box->findText(label) >= 0)
            return box;
    throw std::runtime_error(("Missing choice " + label).toStdString());
}
void until(const std::function<bool()> &ready) {
    QElapsedTimer clock;
    clock.start();
    while (!ready()) {
        if (auto *error = qobject_cast<QMessageBox *>(QApplication::activeModalWidget()))
            throw std::runtime_error(error->text().toStdString());
        require(clock.elapsed() < 90000, "Window workflow timed out");
        QCoreApplication::processEvents(QEventLoop::AllEvents, 10);
        QThread::msleep(2);
    }
}
void makeLunarSer(const QString &path, int n = 12, bool stationary = false, int bayer = 8) {
    constexpr int w = 128, h = 96;
    QFile file(path);
    require(file.open(QIODevice::WriteOnly), "Could not create fixture");
    QByteArray header(178, 0);
    memcpy(header.data(), "LUCAM-RECORDER", 14);
    for (auto [offset, value] : {std::pair{18, bayer}, {26, w}, {30, h}, {34, 16}, {38, n}})
        qToLittleEndian<quint32>(value, header.data() + offset);
    require(file.write(header) == 178, "Incomplete SER header");
    QByteArray row(w * 2, Qt::Uninitialized);
    for (int k = 0; k < n; k++)
        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {
                double a = x - .2 * (stationary ? 0 : k), b = y - .15 * (stationary ? 0 : k);
                double s = 12000 + 4700 * std::sin(.14 * a + .07 * b) + 1800 * std::cos(.033 * a - .19 * b);
                if (bayer == 10) // GBRG with a strong green cast on an otherwise neutral surface.
                    s *= (x % 2) == (y % 2) ? 1. : (x % 2 ? .58 : .65);
                else if ((x % 2) == (y % 2))
                    s *= x % 2 ? .83 : 1.06;
                qToLittleEndian<quint16>(quint16(s), row.data() + 2 * x);
            }
            require(file.write(row) == row.size(), "Incomplete SER frame");
        }
}

// Compare nested controls in pane coordinates, excluding multiline help text.
void checkControlBounds(QWidget *pane) {
    QRegion occupied;
    for (auto *widget : pane->findChildren<QWidget *>()) {
        if (!widget->isVisible() || widget->property("role").toString() == "hint")
            continue;
        auto *label = qobject_cast<QLabel *>(widget);
        if (!label && !qobject_cast<QPushButton *>(widget) && !qobject_cast<QCheckBox *>(widget) &&
            !qobject_cast<QComboBox *>(widget) && !qobject_cast<QAbstractSpinBox *>(widget) &&
            !qobject_cast<QSlider *>(widget))
            continue;
        const QRect bounds(widget->mapTo(pane, QPoint()), widget->size());
        if (!pane->rect().contains(bounds) || occupied.intersects(bounds) ||
            (label && QFontMetricsF(label->font(), label).horizontalAdvance(label->text()) > bounds.width()) ||
            ((qobject_cast<QAbstractButton *>(widget) || qobject_cast<QAbstractSpinBox *>(widget)) &&
             bounds.width() < widget->minimumSizeHint().width())) {
            qWarning() << "Pane" << pane->size() << widget << widget->property("text") << bounds;
            throw std::runtime_error("Control clipped or overlapping a neighbour");
        }
        occupied += bounds;
    }
}

void checkComboLabels(AstroWindow &window) {
    auto *sidebar = window.findChild<QScrollArea *>();
    auto *column = window.findChild<QWidget *>("settingsColumn");
    require(column && column->isAncestorOf(sidebar), "Missing settings column");
    auto *split = qobject_cast<QSplitter *>(column->parentWidget());
    require(split, "Controls sidebar is missing its splitter");
    const auto initial = split->sizes();
    for (int width : {404, 320}) {
        split->setSizes({width, initial[0] + initial[1] - width});
        QApplication::processEvents();
        checkControlBounds(sidebar->widget());
        for (auto *box : window.findChildren<QComboBox *>()) {
            if (!box->isVisible())
                continue;
            QStyleOptionComboBox option;
            option.initFrom(box);
            option.frame = box->hasFrame();
            const QRect field = box->style()->subControlRect(QStyle::CC_ComboBox, &option,
                                                             QStyle::SC_ComboBoxEditField, box);
            const QFontMetricsF metrics(box->font(), box);
            if (sidebar->isAncestorOf(box)) {
                const int right = box->mapTo(sidebar->viewport(), box->rect().topRight()).x();
                if (right >= sidebar->viewport()->width())
                    throw std::runtime_error(QString("Sidebar clips %1: right edge %2, viewport %3, contents %4")
                        .arg(box->currentText()).arg(right).arg(sidebar->viewport()->width())
                        .arg(sidebar->widget()->width()).toStdString());
            }
            for (int i = 0; i < box->count(); ++i) {
                if (qCeil(metrics.horizontalAdvance(box->itemText(i))) > field.width())
                    throw std::runtime_error(("Combo label clipped: " + box->itemText(i)).toStdString());
            }
            if (width == 320 && box->isEnabled()) {
                box->showPopup();
                QApplication::processEvents();
                auto *items = box->view();
                const int available = items->viewport()->width();
                for (int i = 0; i < box->count(); ++i) {
                    const auto index = box->model()->index(i, box->modelColumn());
                    if (items->sizeHintForIndex(index).width() > available ||
                        items->visualRect(index).right() >= available)
                        throw std::runtime_error(("Popup row clipped: " + box->itemText(i)).toStdString());
                }
                box->hidePopup();
            }
        }
    }
    auto *keep = column->findChild<QSlider *>("keepSlider");
    auto *count = column->findChild<QLabel *>("keepCount");
    require(keep && count && keep->isVisible() && count->isVisible(), "Missing keep controls");
    const int saved = keep->value();
    const auto text = count->text();
    QPushButton *header = nullptr;
    for (auto *button : column->findChildren<QPushButton *>())
        if (button->property("role").toString() == "sectionHeader" && button->parentWidget()->isAncestorOf(keep))
            header = button;
    require(header && header->isChecked(), "Missing expanded registration panel");
    header->click();
    require(!keep->isVisible() && !count->isVisible(), "Collapsed panel left controls visible");
    header->click();
    require(keep->isVisible() && count->isVisible() && keep->value() == saved && count->text() == text,
            "Expanding the panel changed the keep selection");
    split->setSizes(initial);
    QApplication::processEvents();
}

void checkExpandedSidebar(AstroWindow &window, QPushButton *stack, QPushButton *save) {
    auto *column = window.findChild<QWidget *>("settingsColumn");
    auto *sidebar = column->findChild<QScrollArea *>();
    auto *split = qobject_cast<QSplitter *>(column->parentWidget());
    split->setSizes({320, split->width() - 320});
    for (auto *box : sidebar->findChildren<QComboBox *>())
        if (box->findText("自定义像素…") >= 0)
            box->setCurrentText("自定义像素…");
    choice(window, "手动输入速率")->setCurrentText("经纬仪公式计算 (纬度/高度/方位)");
    QApplication::processEvents();
    if (sidebar->horizontalScrollBar()->maximum() != 0) {
        qWarning() << "Sidebar" << sidebar->size() << "minimum" << sidebar->minimumSizeHint()
                   << "content" << sidebar->widget()->size() << sidebar->widget()->minimumSizeHint()
                   << "viewport" << sidebar->viewport()->size();
        throw std::runtime_error("Expanded controls need horizontal scrolling");
    }
    for (auto *field : sidebar->findChildren<QAbstractSpinBox *>())
        require(field->isVisible(), "Missing custom size or field rotation input");
    checkControlBounds(sidebar->widget());
    for (auto *button : {stack, save})
        require(button->isVisible() && column->isAncestorOf(button) && !sidebar->isAncestorOf(button) &&
                    column->rect().contains(QRect(button->mapTo(column, QPoint()), button->size())) &&
                    button->width() >= button->minimumSizeHint().width(),
                "Fixed reconstruction or export button is clipped");
}

void checkAbout(AstroWindow &window) {
    const QString credit = QStringLiteral("©️Fluorine Zhu（正七价的氟离子）");
    const QString version = QStringLiteral(ASTRODRIZZLE_VERSION);
    require(window.windowTitle().startsWith("AstroDrizzle Studio v" + version) &&
                window.windowTitle().endsWith(credit),
            "Missing version or copyright in the title bar");
    for (auto *label : window.findChildren<QLabel *>())
        require(label->text() != credit, "Duplicate copyright in the main window");

    QAction *about = nullptr;
    for (auto *top : window.menuBar()->actions()) {
        if (!top->menu() || !top->text().startsWith("帮助"))
            continue;
        for (auto *action : top->menu()->actions())
            if (action->menuRole() == QAction::AboutRole)
                about = action;
    }
    require(about && about->isEnabled(), "Missing About action in Help or macOS application menu");
#ifdef Q_OS_WIN
    require(about->shortcut() == QKeySequence(Qt::Key_F1), "Missing Windows About shortcut");
#endif
    about->trigger();
    QApplication::processEvents();
    auto *dialog = qobject_cast<QDialog *>(QApplication::activeModalWidget());
    require(dialog && dialog->isVisible() && dialog->windowTitle() == "关于 AstroDrizzle Studio",
            "About action did not open the dialog");
    for (const auto &text : {QStringLiteral("AstroDrizzle Studio"), "版本 " + version, credit}) {
        auto *label = labeled<QLabel>(*dialog, text);
        require(label->isVisible() && label->width() >= label->sizeHint().width(), "Clipped About text");
    }
    const QString screenshot = qEnvironmentVariable("ASTRO_ABOUT_SCREENSHOT");
    if (!screenshot.isEmpty())
        require(dialog->grab().save(screenshot), "Could not capture About dialog");
    labeled<QPushButton>(*dialog, "关闭")->click();
    require(!QApplication::activeModalWidget(), "About dialog did not close");
}

void checkPreviewToolbar(AstroWindow &window, const QLabel *psf) {
    auto *selector = choice(window, "Arcsinh 保色");
    auto *balance = labeled<QCheckBox>(window, "中性白平衡预览");
    auto *fit = labeled<QPushButton>(window, "适应");
    auto *track = window.findChild<QSlider *>("playbackSlider");
    auto *viewer = balance->parentWidget();
    const auto bounds = [viewer](const QWidget *widget) {
        return QRect(widget->mapTo(viewer, QPoint()), widget->size());
    };
    const QSize initial = window.size();
    const int minWidth = viewer->minimumWidth(), maxWidth = viewer->maximumWidth();
    // Exercise the actual preview pane independent of the monitor size and splitter position.
    for (int width : {1100, 600, 1100}) {
        viewer->setFixedWidth(width);
        QApplication::processEvents();
        const auto bar = bounds(balance);
        const QRect field = bounds(selector);
        const bool positioned = width == 1100 ? field.top() <= bar.center().y() && bar.center().y() <= field.bottom()
                                              : bar.top() > field.bottom();
        if (!positioned) {
            qWarning() << "Preview pane" << viewer->size() << "stretch" << field << "white balance" << bar;
            throw std::runtime_error("Preview toolbar did not adapt to the pane width");
        }
        QStyleOptionButton option;
        option.initFrom(balance);
        option.text = balance->text();
        const QRect textRect = balance->style()->subElementRect(QStyle::SE_CheckBoxContents, &option, balance);
        require(textRect.width() >= QFontMetricsF(balance->font(), balance).horizontalAdvance(option.text),
                "White balance label is clipped");
        require(bounds(fit).left() - bar.right() >= 12, "Zoom buttons crowd the white balance label");
        require(viewer->rect().contains(bounds(psf)), "PSF label extends past the preview pane");
        require(track && track->width() >= 100 && viewer->rect().contains(bounds(track)),
                "Playback track does not fit the preview pane");
        checkControlBounds(viewer);
        checkControlBounds(track->parentWidget());
    }
    viewer->setMinimumWidth(minWidth);
    viewer->setMaximumWidth(maxWidth);
    window.resize(initial);
    QApplication::processEvents();
}

bool sendWheel(QWidget *widget, int delta, Qt::ScrollPhase phase = Qt::NoScrollPhase) {
    const QPoint center = widget->rect().center();
    const bool touch = phase != Qt::NoScrollPhase;
    QWheelEvent event(center, widget->mapToGlobal(center), QPoint(0, touch ? delta : 0),
                      QPoint(0, touch ? 0 : delta), Qt::NoButton, Qt::NoModifier, phase, false);
    QApplication::sendEvent(widget, &event);
    return event.isAccepted();
}

void checkFrameCachePicker(const QTemporaryDir &root) {
    const auto system = QDir::tempPath();
    const auto chosen = root.filePath(QStringLiteral("帧缓存 测试"));
    require(QDir().mkpath(chosen), "Could not prepare a custom cache directory");
    {
        FrameCachePicker picker;
        picker.resize(260, 34);
        picker.show();
        auto *display = picker.findChild<QLineEdit *>();
        auto *browse = labeled<QPushButton>(picker, "选择…");
        require(picker.directory().isEmpty() && display && display->isReadOnly() &&
                    !labeled<QPushButton>(picker, "恢复默认")->isEnabled(),
                "First run must use system temp");
        QTimer::singleShot(0, &picker, [&] {
            if (auto *dialog = qobject_cast<QFileDialog *>(QApplication::activeModalWidget())) {
                dialog->setDirectory(root.path());
                dialog->selectFile(chosen);
                static_cast<QDialog *>(dialog)->accept();
            }
        });
        browse->click();
        require(QDir(picker.directory()) == QDir(chosen) && display->text() == QDir::toNativeSeparators(chosen),
                "Cache selection not applied");
        require(QDir(chosen).isEmpty(), "Cache write check left temporary files");
        display->setFocus();
        sendWheel(display, -120);
        sendWheel(browse, 10, Qt::ScrollUpdate);
        sendWheel(display, -10, Qt::ScrollMomentum);
        QTimer::singleShot(0, &picker, [] {
            if (auto *dialog = qobject_cast<QFileDialog *>(QApplication::activeModalWidget()))
                dialog->reject();
        });
        browse->click();
        require(QDir(picker.directory()) == QDir(chosen) && QDir::tempPath() == system,
                "Scrolling or cancellation changed the cache path");
    }
    // Reopening after disconnecting a drive must still offer a way to reset.
    require(QDir().rmdir(chosen), "Cache directory is still in use");
    FrameCachePicker reopened;
    require(reopened.directory() == chosen, "Cache preference was lost when reopening");
    labeled<QPushButton>(reopened, "恢复默认")->click();
    require(reopened.directory().isEmpty() && FrameCachePicker().directory().isEmpty(),
            "Restoring the system cache was not persisted");
}

void checkWheelInput(AstroWindow &window) {
    auto check = [](const auto &controls, auto value) {
        for (auto *control : controls) {
            const auto initial = (control->*value)();
            for (bool focus : {false, true}) {
                if (focus && control->isVisible())
                    control->setFocus();
                else
                    control->clearFocus();
                for (int delta : {-120, 120}) {
                    sendWheel(control, delta);
                    for (auto phase : {Qt::ScrollUpdate, Qt::ScrollMomentum})
                        sendWheel(control, delta / 4, phase);
                    require((control->*value)() == initial,
                            "Scrolling changed a parameter or playback position");
                }
            }
        }
    };
    check(window.findChildren<QSpinBox *>(), &QSpinBox::value);
    check(window.findChildren<QDoubleSpinBox *>(), &QDoubleSpinBox::value);
    check(window.findChildren<QSlider *>(), &QSlider::value);
    check(window.findChildren<QComboBox *>(), &QComboBox::currentIndex);
    check(window.findChildren<QCheckBox *>(), &QCheckBox::isChecked);
    auto *area = window.findChild<QWidget *>("settingsColumn")->findChild<QScrollArea *>();
    auto *bar = area->verticalScrollBar();
    auto *box = choice(window, "手动输入速率");
    const int old = bar->value(), setting = box->currentIndex();
    bar->setValue(0);
    require(bar->maximum() > 0, "Expected a scrollable sidebar");
    sendWheel(box, -120);
    require(bar->value() > 0 && box->currentIndex() == setting, "Wheel did not reach the parent sidebar");
    bar->setValue(0);
    sendWheel(box, -12, Qt::ScrollUpdate);
    sendWheel(box, -8, Qt::ScrollMomentum);
    require(bar->value() == std::min(20, bar->maximum()) && box->currentIndex() == setting,
            "Trackpad or momentum scroll did not reach sidebar exactly once");
    bar->setValue(old);
}

void checkDeliberateInput(AstroWindow &window) {
    auto *crop = choice(window, "128 × 128 px");
    const int saved = crop->currentIndex();
    crop->setCurrentIndex(0);
    QKeyEvent down(QEvent::KeyPress, Qt::Key_Down, Qt::NoModifier);
    QApplication::sendEvent(crop, &down);
    require(crop->currentIndex() == 1, "Wheel guard blocked keyboard selection");
    auto *items = crop->view();
    const int height = items->maximumHeight();
    items->setMaximumHeight(64);
    crop->showPopup();
    QApplication::processEvents();
    auto *scroll = items->verticalScrollBar();
    scroll->setValue(0);
    sendWheel(items->viewport(), -120);
    require(scroll->value() > 0 && crop->currentIndex() == 1, "Open choice should scroll without committing");
    crop->hidePopup();
    items->setMaximumHeight(height);
    crop->setCurrentIndex(saved);

    auto *slider = window.findChild<QSlider *>("keepSlider");
    const int original = slider->value();
    QStyleOptionSlider option;
    option.initFrom(slider);
    option.orientation = Qt::Horizontal;
    option.minimum = slider->minimum();
    option.maximum = slider->maximum();
    option.sliderPosition = option.sliderValue = original;
    const auto handle = slider->style()->subControlRect(QStyle::CC_Slider, &option, QStyle::SC_SliderHandle, slider);
    auto mouse = [&](QEvent::Type type, QPoint pos) {
        QMouseEvent event(type, pos, slider->mapToGlobal(pos),
                          type == QEvent::MouseMove ? Qt::NoButton : Qt::LeftButton,
                          type == QEvent::MouseButtonRelease ? Qt::NoButton : Qt::LeftButton, Qt::NoModifier);
        QApplication::sendEvent(slider, &event);
    };
    const QPoint end = handle.center() + QPoint(18, 0);
    mouse(QEvent::MouseButtonPress, handle.center());
    require(slider->isSliderDown(), "Slider handle cannot be grabbed");
    mouse(QEvent::MouseMove, end);
    mouse(QEvent::MouseButtonRelease, end);
    require(slider->value() > original && !slider->isSliderDown(), "Drag failed to set the keep percentage");
    slider->setValue(original);
}

void checkPlayback(AstroWindow &window) {
    auto *play = labeled<QPushButton>(window, "▶ 播放");
    auto *slider = window.findChild<QSlider *>("playbackSlider");
    require(slider && slider->maximum() > 0, "Playback needs at least two frames");
    const int boundary = slider->maximum() >= 99 ? 100 : std::min(10, slider->maximum() + 1);
    auto *bar = slider->parentWidget()->layout();
    const int originalValue = slider->value();
    slider->setValue(std::max(0, boundary - 4));
    QCoreApplication::sendPostedEvents(nullptr, QEvent::LayoutRequest);
    bar->activate();
    const QRect paused = slider->geometry();
    play->click();
    require(play->text().contains("暂停"), "Playback did not start");
    bar->activate();
    const QRect before = slider->geometry();
    int last = slider->value();
    for (int tick = 0; tick < 7; ++tick) {
        until([&] { return slider->value() != last; });
        require(slider->value() == (last + 1) % (slider->maximum() + 1), "Playback skipped a frame");
        last = slider->value();
        bar->activate();
        const QRect after = slider->geometry();
        if (before != after) {
            std::fprintf(stderr, "Frame %d: slider (%d,%d %dx%d) -> (%d,%d %dx%d), bar %dx%d, window %dx%d\n",
                         last + 1, before.x(), before.y(), before.width(), before.height(),
                         after.x(), after.y(), after.width(), after.height(), bar->geometry().width(),
                         bar->geometry().height(), window.width(), window.height());
            throw std::runtime_error("Playback track changed position or width while advancing frames");
        }
    }
    slider->setSliderDown(true);
    slider->setSliderPosition(2);
    QEventLoop drag;
    QTimer::singleShot(180, &drag, &QEventLoop::quit);
    drag.exec();
    require(slider->value() == 2, "Playback timer overrode manual scrubbing");
    slider->setSliderDown(false);
    play->click();
    require(paused == before, "Playback track moved when toggling play/pause");
    slider->setValue(originalValue);
}

void checkRankedPlayback(AstroWindow &window) {
    auto *order = window.findChild<QComboBox *>("playbackOrder");
    auto *filter = choice(window, "仅有效帧 (跳过剔除)");
    auto *track = window.findChild<QSlider *>("playbackSlider");
    auto *keep = window.findChild<QSlider *>("keepSlider");
    auto *table = window.findChild<QTableView *>("frameList");
    auto *graph = static_cast<FrameGraph *>(window.findChild<QWidget *>("frameGraph"));
    require(order && order->isEnabled() && order->currentIndex() == 0 && track && keep && table && graph,
            "Missing playback controls or unexpected default order");
    const auto ranked = graph->qualityOrder();
    const int count = int(ranked.size());
    require(count > 4 && track->maximum() == count - 1 && table->model()->rowCount() == count,
            "Quality ranking lost frames");
    const int saved = track->value();
    auto frameAt = [&](int row) { return table->model()->index(row, 0).data(Qt::UserRole).toInt(); };
    auto scoreAt = [&](int row) { return table->model()->index(row, 3).data().toDouble(); };
    auto checkFrame = [&](int position, int frame, int rank) {
        const auto index = table->currentIndex();
        require(track->value() == position && graph->currentRank() == rank && index.isValid() &&
                    table->selectionModel()->isSelected(index) && frameAt(index.row()) == frame,
                "Playback position, quality marker and selected source frame disagree");
    };
    const int middle = count / 2;
    track->setValue(ranked[middle]);
    checkFrame(ranked[middle], ranked[middle], middle);
    order->setCurrentIndex(1);
    order->setFocus();
    require(!sendWheel(order, 120) && order->currentIndex() == 1, "Wheel changed playback order");
    checkFrame(middle, ranked[middle], middle);
    for (int i = 0; i < count; ++i) {
        require(frameAt(i) == ranked[i], "Frame list and quality order disagree");
        if (i)
            require(scoreAt(i - 1) >= scoreAt(i), "Quality order is not best first");
    }
    const auto before = graph->grab().toImage();
    track->setSliderDown(true);
    track->setSliderPosition(0);
    track->setSliderDown(false);
    checkFrame(0, ranked[0], 0);
    const auto after = graph->grab().toImage();
    // Ignore captions. Both the quality and time plots must visibly follow a seek.
    for (int x : {0, before.width() / 2}) {
        const QRect plot(x, before.height() / 2, before.width() / 2, before.height() / 2);
        require(before.copy(plot) != after.copy(plot), "Playback did not move both graph markers");
    }
    auto *play = labeled<QPushButton>(window, "▶ 播放");
    play->click();
    until([&] { return track->value() != 0; });
    play->click();
    checkFrame(1, ranked[1], 1);
    filter->setCurrentIndex(2);
    labeled<QPushButton>(window, "剔除当前帧")->click();
    checkFrame(1, ranked[1], -1);
    filter->setCurrentIndex(0);
    track->setValue(1);
    checkFrame(1, ranked[2], 1);
    labeled<QPushButton>(window, "恢复全部")->click();
    checkFrame(2, ranked[2], 2);
    filter->setCurrentIndex(1);
    const int last = astro::retainedFrameCount(count, keep->value() / 100.) - 1;
    require(track->maximum() == last, "Top N filter ignored in quality order");
    track->setValue(last);
    checkFrame(last, ranked[last], last);
    filter->setCurrentIndex(0);
    order->setCurrentIndex(0);
    checkFrame(ranked[last], ranked[last], last);
    track->setValue(saved);
}

enum class ExportAction { Create, CancelOverwrite, Overwrite };

void exportThroughDialog(AstroWindow &window, const QString &path,
                         ExportAction action = ExportAction::Create, const QString &expectedDir = {},
                         bool omitSuffix = false) {
    // Run actual QFileDialog interaction inside its nested event loop.
    int confirmations = 0;
    bool submitted = false, correctPath = false;
    const QFileInfo target(path);
    QTimer choose;
    choose.setInterval(10);
    QObject::connect(&choose, &QTimer::timeout, &choose, [&] {
        auto *modal = QApplication::activeModalWidget();
        if (auto *prompt = qobject_cast<QMessageBox *>(modal)) {
            ++confirmations;
            correctPath = (prompt->text() + prompt->informativeText()).contains(QDir::toNativeSeparators(path))
                          && prompt->defaultButton() == prompt->button(QMessageBox::Cancel);
            auto *button = prompt->button(action == ExportAction::Overwrite ? QMessageBox::Save
                                                                            : QMessageBox::Cancel);
            if (button)
                button->click();
            else
                prompt->reject();
            return;
        }
        if (auto *dialog = qobject_cast<QFileDialog *>(modal); dialog && !submitted) {
            submitted = true;
            if (!expectedDir.isEmpty() && dialog->directory() != QDir(expectedDir)) {
                dialog->reject();
                return;
            }
            dialog->setDirectory(target.absolutePath());
            for (const auto &name : dialog->nameFilters()) {
                if (name.contains("*." + target.suffix())) {
                    dialog->selectNameFilter(name);
                    break;
                }
            }
            auto *edit = dialog->findChild<QLineEdit *>("fileNameEdit");
            if (edit)
                edit->setText(omitSuffix ? target.completeBaseName() : target.fileName());
            auto *preview = dialog->findChild<QPlainTextEdit *>("exportDestination");
            if (!preview || preview->toPlainText() != QDir::toNativeSeparators(path)) {
                dialog->reject();
                return;
            }
            for (auto *box : dialog->findChildren<QComboBox *>()) {
                const int before = box->currentIndex();
                box->setFocus();
                sendWheel(box, -120);
                if (before != box->currentIndex()) {
                    dialog->reject();
                    return;
                }
            }
            QMetaObject::invokeMethod(dialog, "accept", Qt::QueuedConnection);
            correctPath = true;
        }
    });
    choose.start();
    labeled<QPushButton>(window, "导出结果文件…")->click();
    choose.stop();
    require(submitted && correctPath, "Wrong export directory, destination preview, or overwrite prompt");
    require(confirmations == (action == ExportAction::Create ? 0 : 1), "Incorrect overwrite confirmation count");
    if (action == ExportAction::CancelOverwrite)
        return;
    until([&] {
        return QFileInfo::exists(path) && labeled<QPushButton>(window, "导出结果文件…")->isEnabled();
    });
    require(QFileInfo(path).size() > 0, "Export file is empty");
}

void checkExportFallback(AstroWindow &window, const QTemporaryDir &dir) {
    const auto source = dir.filePath("FITS input/");
    require(QDir().mkpath(source), "Missing FITS input folder");
    const auto missing = dir.filePath("removed");
    QSettings().setValue("export/lastDirectory", missing);
    bool correct = false;
    QTimer::singleShot(0, &window, [&] {
        if (auto *dialog = qobject_cast<QFileDialog *>(QApplication::activeModalWidget())) {
            const auto file = dialog->selectedFiles().value(0);
            correct = dialog->directory() == QDir(dir.path()) && QFileInfo(file).fileName().startsWith("FITS input_");
            dialog->reject();
        }
    });
    const auto path = chooseExportPath(&window, source, {}, {});
    require(correct && path.isEmpty() && QSettings().value("export/lastDirectory").toString() == missing,
            "Missing remembered directory did not fall back to the parent of the FITS folder");
}

void checkOverwrite(AstroWindow &window, const QTemporaryDir &dir) {
    const QString folder = dir.filePath("月面 结果");
    require(QDir().mkpath(folder), "Failed to create second export directory");
    const auto sameName = dir.filePath("stack.fit");
    const auto selected = QDir(folder).filePath("stack.fit");
    QFile other(sameName), old(selected);
    require(other.open(QIODevice::WriteOnly) && old.open(QIODevice::WriteOnly), "Missing export fixtures");
    other.write("same name, different directory");
    other.close();
    old.write("original");
    old.close();
    exportThroughDialog(window, selected, ExportAction::CancelOverwrite, dir.path());
    require(old.open(QIODevice::ReadOnly) && old.readAll() == "original", "Cancelled overwrite changed file");
    old.close();
    exportThroughDialog(window, selected, ExportAction::Overwrite, dir.path(), true);
    require(old.open(QIODevice::ReadOnly) && old.read(6) == "SIMPLE", "Selected file not replaced");
    require(other.open(QIODevice::ReadOnly) && other.readAll() == "same name, different directory",
            "Changed same name in another folder");
    require(QSettings().value("export/lastDirectory").toString() == folder, "Export folder not persisted");
}

void checkComparisonCanvas() {
    AstroCanvas canvas(nullptr);
    canvas.resize(260, 128);
    auto result = std::make_shared<astro::Image>();
    result->planes.emplace_back(128, 128, CV_32F, cv::Scalar(.25));
    QImage frame(64, 64, QImage::Format_RGB888);
    frame.fill(Qt::red);
    canvas.showComparison(frame, result, 2, 3, {1, 1, 1}, true);
    canvas.magnify(1);
    auto snapshot = [&] {
        QImage rendered(canvas.size(), QImage::Format_RGB32);
        canvas.render(&rendered);
        return rendered;
    };
    const auto first = snapshot();
    require(first.pixelColor(64, 64) == QColor(Qt::red) && first.pixelColor(129, 64).red() == 70 &&
                first.pixelColor(196, 64).red() == 64,
            "Comparison halves or separator not centered");
    frame.fill(Qt::green);
    canvas.showComparison(frame, result, 2, 3, {1, 1, 1}, false);
    const auto second = snapshot();
    require(second.pixelColor(64, 64) == QColor(Qt::green) &&
                second.pixelColor(196, 64) == first.pixelColor(196, 64),
            "Playing a frame changed the comparison result");
    canvas.showComparison(frame, result, 2, 3, {2, 1, 1}, false);
    require(snapshot().pixelColor(196, 64).red() == 128, "Stale comparison white balance");
    canvas.showComparison(frame, result, 2, 2, {2, 1, 1}, false);
    require(snapshot().pixelColor(196, 64).red() == 255, "Stale comparison stretch");
    canvas.showImage(frame, {}, true, false);
    require(snapshot().pixelColor(130, 64) == QColor(Qt::green), "Comparison persisted in single view");
    canvas.magnify(1);
    QString zoom;
    canvas.info = [&](const QString &text) { zoom = text; };
    require(sendWheel(&canvas, 120) && zoom.startsWith("缩放 120%"), "Preview wheel zoom stopped working");
    require(sendWheel(&canvas, -40, Qt::ScrollUpdate) && zoom.startsWith("缩放 100%"),
            "Preview trackpad zoom stopped working");
}

void checkPreviewBalance(AstroWindow &window, const QTemporaryDir &dir) {
    std::vector<cv::Mat> flat;
    for (float level : {.125f, .375f, .25f})
        flat.emplace_back(12, 12, CV_32F, cv::Scalar(level));
    flat[1].at<float>(0, 0) = 1.f;
    flat[2].at<float>(0, 1) = 0.f;
    const auto gains = previewBalance(flat);
    require(gains && *gains == std::array<double, 3>{3., 1., 1.5},
            "Flat highlights or clipped samples broke the neutral preview");
    for (auto &channel : flat)
        channel.setTo(0);
    require(!previewBalance(flat), "An empty frame must not set the sequence white balance");

    const auto path = dir.filePath("moon-green.ser");
    makeLunarSer(path, 6, false, 10);
    auto *canvas = window.findChild<QWidget *>("previewCanvas");
    auto *balance = labeled<QCheckBox>(window, "中性白平衡预览");
    auto *scan = labeled<QPushButton>(window, "1. 扫描并提取帧");
    auto *align = labeled<QPushButton>(window, "2. 亚像素配准与质量评分");
    auto *stack = labeled<QPushButton>(window, "3. 执行 Drizzle 重建");
    require(canvas, "Missing preview canvas");
    window.openSource(path);
    until([&] { return scan->isEnabled(); });
    choice(window, "Gamma (0.55)")->setCurrentText("Gamma (0.55)");
    labeled<QCheckBox>(window, "显示 AP 网格")->setChecked(false);
    auto sample = [&](bool enabled) {
        balance->setChecked(enabled);
        QImage image(canvas->size(), QImage::Format_RGB32);
        canvas->render(&image);
        // Average an interior patch clear of the alignment crosshair at 1:1.
        const QRect patch(image.rect().center() + QPoint(8, 8), QSize(24, 20));
        return image.copy(patch).scaled(1, 1, Qt::IgnoreAspectRatio, Qt::SmoothTransformation).pixelColor(0, 0);
    };
    auto check = [&](const char *stage) {
        labeled<QPushButton>(window, "1:1")->click();
        const QColor raw = sample(false), wb = sample(true);
        std::printf("Preview %s RGB: off %d %d %d, on %d %d %d\n", stage, raw.red(), raw.green(), raw.blue(),
                    wb.red(), wb.green(), wb.blue());
        require(raw.green() > std::max(raw.red(), raw.blue()) + 20, "Fixture lost the green cast");
        require(wb.green() > 80 && std::abs(wb.green() - wb.red()) < 8 && std::abs(wb.green() - wb.blue()) < 8,
                "Neutral preview did not balance a green Bayer frame before reconstruction");
        require(sample(false) == raw, "Unchecking white balance did not restore the original colors");
        balance->setChecked(true);
    };
    check("loaded");
    scan->click();
    until([&] { return align->isEnabled(); });
    check("extracted");
    align->click();
    until([&] { return stack->isEnabled(); });
    require(choice(window, "单帧原始 / 验色")->currentIndex() == 1, "Missing aligned single-frame preview");
    check("aligned");
}

void checkRotatingPlayback(AstroWindow &window, const QTemporaryDir &dir) {
    // A ten-minute time lapse with two off-axis targets. Recover the actual angle
    // between them from the rendered view, independent of the global XY shift.
    constexpr int w = 192, h = 160, n = 24;
    constexpr double speed = .157;
    QFile file(dir.filePath("moon-rotation.ser"));
    require(file.open(QIODevice::WriteOnly), "Could not write rotating fixture");
    QByteArray header(178, 0), pixels(w * h, Qt::Uninitialized), times(n * 8, Qt::Uninitialized);
    memcpy(header.data(), "LUCAM-RECORDER", 14);
    for (auto [offset, value] : {std::pair{26, w}, {30, h}, {34, 8}, {38, n}})
        qToLittleEndian<quint32>(value, header.data() + offset);
    file.write(header);
    for (int i = 0; i < n; ++i) {
        const double minutes = 10. * i / (n - 1);
        qToLittleEndian<quint64>(quint64(6.e8 * minutes), times.data() + 8 * i);
        const double angle = speed * minutes * CV_PI / 180.;
        const double dx = 54 * std::cos(angle) - 22 * std::sin(angle);
        const double dy = 54 * std::sin(angle) + 22 * std::cos(angle);
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x) {
                const int side = x < w / 2 ? -1 : 1;
                const double u = x - w / 2 - side * dx, v = y - h / 2 - side * dy;
                pixels[y * w + x] = char(qRound((210 + 20 * side) * std::exp(-(u * u + v * v) / 40)));
            }
        file.write(pixels);
    }
    file.write(times);
    file.close();
    auto *scan = labeled<QPushButton>(window, "1. 扫描并提取帧");
    auto *align = labeled<QPushButton>(window, "2. 亚像素配准与质量评分");
    auto *stack = labeled<QPushButton>(window, "3. 执行 Drizzle 重建");
    auto *view = choice(window, "单帧原始 / 验色");
    auto *rotation = choice(window, "手动输入速率");
    auto *track = window.findChild<QSlider *>("playbackSlider");
    auto *canvas = window.findChild<QWidget *>("previewCanvas");
    auto *angleLabel = window.findChild<QLabel *>("previewRotation");
    require(track && canvas && angleLabel, "Missing registered preview controls");
    window.openSource(file.fileName());
    until([&] { return scan->isEnabled(); });
    auto *balance = labeled<QCheckBox>(window, "中性白平衡预览");
    const auto mono = canvas->grab().toImage();
    balance->setChecked(false);
    require(mono == canvas->grab().toImage(), "New mono source inherited the previous Bayer balance");
    balance->setChecked(true);
    require(rotation->currentIndex() == 1, "Lunar mode must enable automatic derotation by default");
    rotation->setCurrentIndex(0);
    scan->click();
    until([&] { return align->isEnabled(); });
    align->click();
    until([&] { return stack->isEnabled(); });
    rotation->setCurrentIndex(1);
    align->click();
    until([&] { return stack->isEnabled(); });
    labeled<QCheckBox>(window, "显示 AP 网格")->setChecked(false);
    choice(window, "无 (不拉伸)")->setCurrentText("无 (不拉伸)");
    auto measure = [&](int frame) {
        track->setValue(frame);
        labeled<QPushButton>(window, "1:1")->click();
        QImage rendered(canvas->size(), QImage::Format_RGB32);
        canvas->render(&rendered);
        QPointF centers[2];
        for (int i = 0; i < 2; ++i) {
            const QPoint p = rendered.rect().center() + (2 * i - 1) * QPoint(54, 22);
            double weight = 0;
            for (int y = p.y() - 16; y <= p.y() + 16; ++y)
                for (int x = p.x() - 16; x <= p.x() + 16; ++x) {
                    const double v = qGreen(rendered.pixel(x, y));
                    weight += v;
                    centers[i] += QPointF(x, y) * v;
                }
            require(weight > 1000, "Missing target in rotation preview");
            centers[i] /= weight;
        }
        const QPointF delta = centers[1] - centers[0];
        return std::atan2(delta.y(), delta.x()) * 180 / CV_PI;
    };
    auto sweep = [&] {
        const double first = measure(0);
        return measure(n - 1) - first;
    };
    const double corrected = sweep();
    require(angleLabel->isVisible(), "No correction readout after re-alignment");
    view->setCurrentIndex(2);
    const double raw = sweep();
    std::printf("Preview rotation (degrees): raw %.5f, corrected %.5f\n", raw, corrected);
    require(!angleLabel->isVisible() && std::abs(raw - speed * 10) < .03 && std::abs(corrected) < .06,
            "Auto derotation failed in playback or changed the raw preview");
    rotation->setCurrentIndex(0);
    view->setCurrentIndex(1);
    require(std::abs(sweep() - raw) < .03, "Disabled derotation still applied a correction");
}

void checkCacheRecovery(const QTemporaryDir &dir) {
    const QString key = "import/frameCacheDirectory";
    const auto missing = dir.filePath("disconnected-drive");
    QSettings().setValue(key, missing);
    QTemporaryDir volume(dir.filePath("新盘-XXXXXX"));
    require(volume.isValid(), "Cannot create second cache location");
    const auto folder = dir.filePath("moon-cache");
    require(QDir().mkpath(folder), "Cannot create FITS folder");
    QFile fits(QDir(folder).filePath("Moon_001.fits"));
    QByteArray header;
    for (auto card : {"SIMPLE  = T", "BITPIX  = 8", "NAXIS   = 2", "NAXIS1  = 64", "NAXIS2  = 64", "END"})
        header += QByteArray(card).leftJustified(80);
    require(fits.open(QIODevice::WriteOnly) &&
                fits.write(header.leftJustified(2880) + QByteArray(4096, 42)) == 6976, "Missing FITS data");
    fits.close();
    QFile unrelated(volume.filePath("astrodrizzle-do-not-remove.raw"));
    require(unrelated.open(QIODevice::WriteOnly) && unrelated.write("safe", 4) == 4, "Missing sibling file");
    unrelated.close();
    AstroWindow window(true, 0); // Exercise Windows controls on all CI hosts with a tiny spill threshold.
    window.show();
    checkDeliberateInput(window);
    auto *space = window.findChild<QLabel *>("cacheCapacity");
    auto *close = labeled<QPushButton>(window, "关闭当前素材并释放缓存");
    auto *scan = labeled<QPushButton>(window, "1. 扫描并提取帧");
    auto *mode = choice(window, "月面 / 太阳表面 (多点地貌对齐 AP)");
    require(space && space->text().contains("空间未知") && !close->isEnabled(), "Invalid initial cache state");
    bool retry = false, picked = false;
    QTimer driver;
    QObject::connect(&driver, &QTimer::timeout, &driver, [&] {
        auto *modal = QApplication::activeModalWidget();
        if (auto *prompt = qobject_cast<QMessageBox *>(modal)) {
            if (!retry && prompt->text().contains("disconnected-drive")) {
                retry = true;
                labeled<QPushButton>(*prompt, "更换目录并重试")->click();
            } else {
                prompt->reject();
            }
        } else if (auto *dialog = qobject_cast<QFileDialog *>(modal)) {
            picked = true;
            dialog->setDirectory(dir.path());
            dialog->selectFile(volume.path());
            static_cast<QDialog *>(dialog)->accept();
        }
    });
    driver.start(10);
    window.openSource(folder);
    require(!close->isEnabled(), "Closing a source during import must be disabled");
    mode->setCurrentIndex(1);
    mode->setCurrentIndex(0); // Override automatic lunar detection during the failed load.
    until([&] { return labeled<QPushButton>(window, "打开 FITS 文件夹")->isEnabled(); });
    driver.stop();
    require(retry && picked && scan->isEnabled() && close->isEnabled() && mode->currentIndex() == 0 &&
                space->text().contains("当前素材缓存") && QDir(QSettings().value(key).toString()) == QDir(volume.path()),
            "Retry did not preserve source, mode, or new cache directory");
    auto files = [&] { return QDir(volume.path()).entryList(QDir::Files | QDir::Hidden); };
    require(files().size() == 2, "Frame cache was not created on the chosen volume");
    checkWheelInput(window);
    scan->click();
    until([&] { return close->isEnabled(); });
    auto confirm = [&](QMessageBox::StandardButton answer) {
        QTimer::singleShot(0, &window, [answer] {
            if (auto *prompt = qobject_cast<QMessageBox *>(QApplication::activeModalWidget()))
                prompt->button(answer)->click();
        });
        close->click();
    };
    confirm(QMessageBox::Cancel);
    require(scan->isEnabled() && files().size() == 2, "Cancelling close discarded active data");
    confirm(QMessageBox::Yes);
    until([&] { return files().size() == 1; });
    require(!scan->isEnabled() && !close->isEnabled() && unrelated.size() == 4 && fits.size() == 6976,
            "Close removed another file or left an active source");
    labeled<QPushButton>(window, "恢复默认")->click();
}

void checkImportCancellation(const QTemporaryDir &dir) {
    // The folder name has no target information. Its first science file does.
    const auto folder = dir.filePath("lights");
    require(QDir().mkpath(folder), "Cannot create lights directory");
    QFile fits(QDir(folder).filePath("Moon_001.fits"));
    QByteArray header;
    for (auto card : {"SIMPLE  = T", "BITPIX  = 8", "NAXIS   = 2", "NAXIS1  = 64", "NAXIS2  = 64", "END"})
        header += QByteArray(card).leftJustified(80);
    require(fits.open(QIODevice::WriteOnly) &&
                fits.write(header.leftJustified(2880) + QByteArray(4096, 42)) == 6976,
            "Cannot create lunar FITS");
    fits.close();
    const auto video = dir.filePath("planet.ser");
    makeLunarSer(video);
    AstroWindow window;
    window.show();
    auto *mode = choice(window, "月面 / 太阳表面 (多点地貌对齐 AP)");
    auto *scan = labeled<QPushButton>(window, "1. 扫描并提取帧");
    auto *align = labeled<QPushButton>(window, "2. 亚像素配准与质量评分");
    auto *cancel = labeled<QPushButton>(window, "取消");
    auto *open = labeled<QPushButton>(window, "打开 FITS 文件夹");
    window.openSource(folder);
#ifdef Q_OS_WIN
    require(!window.findChild<QWidget *>("frameCachePicker")->isEnabled(),
            "The location must be stable during import");
#endif
    require(cancel->isEnabled() && mode->isEnabled() && !open->isEnabled() && !scan->isEnabled(),
            "Cannot cancel or correct the target during load");
    until([&] { return scan->isEnabled(); });
    require(mode->currentIndex() == 1, "Did not use lunar FITS filenames to infer target");
    window.openSource(video);
    mode->setFocus();
    sendWheel(mode, -120);
    require(mode->currentIndex() == 1, "Wheel changed target while loading");
    mode->setCurrentIndex(0);
    QKeyEvent esc(QEvent::KeyPress, Qt::Key_Escape, Qt::NoModifier);
    QApplication::sendEvent(mode, &esc);
    require(!cancel->isEnabled(), "Escape did not cancel loading");
    until([&] { return open->isEnabled(); });
    require(mode->currentIndex() == 1 && scan->isEnabled(), "Aborted import changed the old session");
    labeled<QLabel>(window, "已取消");
    window.openSource(folder);
    mode->setCurrentIndex(0);
    until([&] { return scan->isEnabled(); });
    require(mode->currentIndex() == 0, "Auto detection overrode an explicit choice during load");
    scan->click();
    require(mode->isEnabled() && cancel->isEnabled(), "Target was locked during a scan");
    mode->setCurrentIndex(1);
    require(!cancel->isEnabled(), "Mode change failed to stop the old scan");
    require(mode->isEnabled(), "Target locked during a pending rescan");
    mode->setCurrentIndex(2);
    mode->setCurrentIndex(0);
    until([&] { return scan->isEnabled(); });
    require(align->isEnabled(), "Returning to the original target lost the scan");
    scan->click();
    mode->setCurrentIndex(1);
    until([&] { return scan->isEnabled(); });
    require(mode->currentIndex() == 1 && align->isEnabled(), "Corrected mode required a second scan click");
    window.openSource(video);
    cancel->click();
    until([&] { return align->isEnabled(); });
    require(mode->currentIndex() == 1, "Cancelling replacement discarded the previous scan");

    // Long recordings are not necessarily planets. Exercise the previous
    // frame-count fallback with just 140 KiB of synthetic sensor data.
    QFile generic(dir.filePath("lights.ser"));
    QByteArray ser(178, 0);
    ser.replace(0, 14, "LUCAM-RECORDER");
    for (auto [offset, value] : {std::pair{26, 16}, {30, 16}, {34, 8}, {38, 558}})
        qToLittleEndian<quint32>(value, ser.data() + offset);
    require(generic.open(QIODevice::WriteOnly) && generic.write(ser) == 178 &&
                generic.resize(178 + 16 * 16 * 558),
            "Cannot create long SER fixture");
    generic.close();
    window.openSource(generic.fileName());
    until([&] { return scan->isEnabled(); });
    require(mode->currentIndex() == 1 && !align->isEnabled(), "Frame count overrode the current target");
}

void checkPatternChange(const QTemporaryDir &dir) {
    const auto path = dir.filePath("moon-bayer.ser");
    makeLunarSer(path, 8, false, 10);
    AstroWindow window;
    window.show();
    auto *scan = labeled<QPushButton>(window, "1. 扫描并提取帧");
    auto *align = labeled<QPushButton>(window, "2. 亚像素配准与质量评分");
    auto *stack = labeled<QPushButton>(window, "3. 执行 Drizzle 重建");
    auto *bayer = choice(window, "GRBG (PixInsight/Siril 显示序)");
    auto *sensor = choice(window, "彩色 Bayer (OSC)");
    auto *table = window.findChild<QTableView *>("frameList");
    auto *scrub = window.findChild<QSlider *>("playbackSlider");
    window.openSource(path);
    until([&] { return scan->isEnabled(); });
    scan->click();
    require(bayer->isEnabled() && sensor->isEnabled(), "Lunar Bayer controls locked during scan");
    bayer->setFocus();
    sendWheel(bayer, -120);
    require(bayer->currentData() == "GBRG", "Wheel changed the CFA during extraction");
    bayer->setCurrentIndex(bayer->findData("RGGB"));
    until([&] { return align->isEnabled(); });
    const auto sharpness = [table] { return table->model()->index(0, 3).data().toString(); };
    const auto redFirst = sharpness();
    bayer->setCurrentIndex(bayer->findData("GRBG"));
    auto *label = window.findChild<QLabel *>("sourceLabel");
    require(label && label->text().contains("GRBG") && label->toolTip().contains("GBRG"),
            "Source label must distinguish the current CFA from the file tag");
    require(align->isEnabled() && table->model()->rowCount() == 8 && sharpness() != redFirst,
            "Pattern edit lost the scan or used stale green scores");
    labeled<QPushButton>(window, "剔除当前帧")->click();
    require(scrub->maximum() == 6, "Expected one manual exclusion");
    align->click();
    until([&] { return stack->isEnabled(); });
    bayer->setCurrentIndex(bayer->findData("GRBG"));
    require(stack->isEnabled(), "Reselecting the same pattern invalidated registration");
    bayer->setCurrentIndex(bayer->findData("GBRG"));
    require(stack->isEnabled() && scrub->maximum() == 6, "Swapping R/B lost lunar registration");
    bayer->setCurrentIndex(bayer->findData("BGGR"));
    require(!stack->isEnabled() && align->isEnabled() && scrub->maximum() == 6,
            "Green lattice change must invalidate only alignment and reconstruction");
    sensor->setCurrentIndex(1);
    require(align->isEnabled() && !bayer->isEnabled(), "Switch to mono lost lunar extraction");
    sensor->setCurrentIndex(0);
    require(align->isEnabled() && scrub->maximum() == 6, "Switch to Bayer lost manual exclusions");
}

void checkRepeatedAdvice(const QTemporaryDir &dir) {
    const auto path = dir.filePath("moon-keep.ser");
    // At 64 frames the 1x and 2x sampling plans need different keep fractions.
    makeLunarSer(path, 64);
    AstroWindow window;
    window.show();
    auto *scan = labeled<QPushButton>(window, "1. 扫描并提取帧");
    auto *align = labeled<QPushButton>(window, "2. 亚像素配准与质量评分");
    auto *stack = labeled<QPushButton>(window, "3. 执行 Drizzle 重建");
    auto *save = labeled<QPushButton>(window, "导出结果文件…");
    auto *recommend = labeled<QPushButton>(window, "推荐比例");
    auto *keep = window.findChild<QSlider *>("keepSlider");
    auto *width = window.findChild<QDoubleSpinBox *>("kernelWidth");
    auto *scale = choice(window, "1.0 ×");
    auto *rotation = choice(window, "手动输入速率");
    window.openSource(path);
    until([&] { return scan->isEnabled(); });
    choice(window, "月面 / 太阳表面 (多点地貌对齐 AP)")->setCurrentIndex(1);
    scale->setCurrentText("2.0 ×");
    scan->click();
    until([&] { return align->isEnabled(); });
    align->click();
    until([&] { return stack->isEnabled(); });
    const int first = keep->value();
    scale->setCurrentText("1.0 ×");
    rotation->setCurrentText("手动输入速率");
    window.findChild<QDoubleSpinBox *>("rotationRate")->setValue(-.317);
    stack->click();
    until([&] { return save->isEnabled(); });
    const int rebuilt = keep->value();
    const double applied = width->value();
    recommend->click();
    until([&] { return recommend->isEnabled(); });
    require(first != keep->value(), "Fixture did not exercise a change of recommendation");
    require(keep->value() == rebuilt && width->value() == applied,
            "Automatic and explicit recommendations disagree after Drizzle");
    require(save->isEnabled(), "Identical advice discarded the Drizzle result");
    keep->setValue(37);
    scale->setCurrentText("2.0 ×");
    stack->click();
    until([&] { return save->isEnabled(); });
    require(keep->value() == 37, "Automatic advice overwrote a manual keep fraction");
    labeled<QCheckBox>(window, "配准/调参后自动推荐核参数")->setChecked(false);
    recommend->click();
    until([&] { return recommend->isEnabled(); });
    require(keep->value() != 37 && !save->isEnabled(), "Explicit recommendation did not replace manual keep");
    rotation->setCurrentIndex(0);
    require(window.findChild<QTimer *>("kernelAdviceTimer")->isActive(),
            "Auto keep refresh depends on automatic kernel selection");
    stack->click();
    until([&] { return save->isEnabled(); });
    require(keep->value() == first, "Rebuild used an obsolete recommendation");
}

void checkLunarSettings(AstroWindow &window, const QTemporaryDir &dir) {
    // Identical frames make the selected set the same for every AP. The union in
    // NFRAMES can then be compared with the global playback count.
    const auto path = dir.filePath("moon-static.ser");
    makeLunarSer(path, 15, true);
    auto *scan = labeled<QPushButton>(window, "1. 扫描并提取帧");
    auto *align = labeled<QPushButton>(window, "2. 亚像素配准与质量评分");
    auto *stack = labeled<QPushButton>(window, "3. 执行 Drizzle 重建");
    auto *save = labeled<QPushButton>(window, "导出结果文件…");
    window.openSource(path);
    until([&] { return scan->isEnabled(); });
    choice(window, "月面 / 太阳表面 (多点地貌对齐 AP)")->setCurrentIndex(1);
    auto *grid = choice(window, "自动检测 (推荐)");
    require(grid->isVisible() && grid->currentIndex() == 0, "Expected auto grid detection");
    grid->setFocus();
    sendWheel(grid, -120);
    require(grid->currentIndex() == 0, "Wheel changed grid suppression");
    grid->setCurrentText("关闭抑制");
    scan->click();
    until([&] { return align->isEnabled(); });

    auto *rotation = choice(window, "手动输入速率");
    auto *rate = window.findChild<QDoubleSpinBox *>("rotationRate");
    require(rate, "Missing field rotation rate");
    rotation->setCurrentText("手动输入速率");
    rate->setValue(5);
    rotation->setCurrentText("自动图像测算 (推荐)");
    require(rate->isReadOnly() && rate->value() == 0, "Automatic rotation inherited a manual rate");
    align->click();
    until([&] { return stack->isEnabled(); });
    require(rate->value() == 0, "An undersized sequence reused a stale rotation estimate");
    require(labeled<QLabel>(window, "未测得场旋")->isVisible(), "Missing rotation estimation warning");
    rotation->setCurrentText("经纬仪公式计算 (纬度/高度/方位)");
    auto setAngle = [&](const QString &caption, double value) {
        auto *spin = qobject_cast<QDoubleSpinBox *>(labeled<QLabel>(window, caption)->buddy());
        require(spin, "Missing observing angle input");
        spin->setValue(value);
    };
    setAngle("观测纬度", 0);
    setAngle("目标高度角", 89.5);
    setAngle("目标方位角", 0);
    labeled<QPushButton>(window, "按天体位置计算速率")->click();
    require(std::abs(rate->value() - 28.726) < .0005, "Near-zenith rate was clipped");
    rotation->setCurrentText("手动输入速率");
    require(rate->value() == 5, "Formula overwrote the saved manual rotation rate");
    rotation->setCurrentText("关闭 (赤道仪 / 短时凌过)");

    auto *keep = window.findChild<QSlider *>("keepSlider");
    auto *filter = choice(window, "仅有效帧 (跳过剔除)");
    auto *scrub = window.findChild<QSlider *>("playbackSlider");
    require(keep && scrub && filter->itemText(1).contains("全局质量") && filter->itemText(1).contains("Top N%"),
            "Playback filter must describe a global ranking");
    filter->setCurrentIndex(1);
    keep->setValue(70);
    labeled<QLabel>(window, "70% (10 帧)");
    require(scrub->maximum() == 9, "15 frames at 70% should retain 10, rounding ties to even");
    filter->setCurrentIndex(0);

    auto *width = window.findChild<QDoubleSpinBox *>("kernelWidth");
    auto *timer = window.findChild<QTimer *>("kernelAdviceTimer");
    auto *automatic = labeled<QCheckBox>(window, "配准/调参后自动推荐核参数");
    require(width && timer, "Missing kernel controls");
    width->setValue(.15);
    automatic->setChecked(true);
    choice(window, "3.0 ×")->setCurrentText("3.0 ×");
    // Deliberately do not process events between changing scale and rebuilding.
    require(timer->isActive() && stack->isEnabled(), "Expected a pending kernel recommendation");
    stack->click();
    until([&] { return save->isEnabled(); });
    const auto applied = width->value();
    require(applied > .15 && !timer->isActive(), "Immediate reconstruction skipped pending kernel advice");
    const auto exported = dir.filePath("moon-immediate.fit");
    exportThroughDialog(window, exported);
    QFile file(exported);
    require(file.open(QIODevice::ReadOnly), "Missing immediate reconstruction FITS");
    const auto header = file.read(2880);
    auto value = [&](const QByteArray &key) {
        const auto offset = header.indexOf(key.leftJustified(8) + "= ");
        require(offset >= 0, "Missing FITS keyword");
        return header.mid(offset + 10, 20).trimmed().toDouble();
    };
    require(value("DRZSCALE") == 3 && value("DRZPARAM") == applied && value("NFRAMES") == 10,
            "FITS parameters or selected count differ from the displayed settings");
    require(header.contains("ROTMODE = 'OFF") && value("APSIZE") > 0 && header.contains(ASTRODRIZZLE_VERSION),
            "Missing rotation, resolved AP size or build version");
    require(header.contains("DRZGRID = 'OFF'") && header.contains("DRZCENTR= 'ON'") &&
                header.contains("DRZGMODE= 'OFF'"),
            "Grid mode disabled the independent sampling correction");
    grid->setCurrentText("始终抑制");
    require(!save->isEnabled() && !grid->isEnabled(), "Grid refresh must not export stale pixels");
    until([&] { return save->isEnabled(); });
    require(stack->isEnabled() && !timer->isActive() &&
                window.findChild<QPlainTextEdit *>()->toPlainText().contains("已复用原始投影"),
            "Changing grid mode should reuse the projection");
    const auto filtered = dir.filePath("moon-filtered.fit");
    exportThroughDialog(window, filtered);
    QFile updated(filtered);
    require(updated.open(QIODevice::ReadOnly) && updated.read(2880).contains("DRZGMODE= 'ON'"),
            "Reprocessed grid mode not recorded at export");
    grid->setCurrentIndex(0);
    labeled<QPushButton>(window, "取消")->click();
    until([&] { return save->isEnabled(); });
    require(grid->currentText() == "始终抑制", "Cancelled grid refresh desynchronized output and controls");
    grid->setCurrentIndex(0);
    until([&] { return save->isEnabled(); });
    auto *recommend = labeled<QPushButton>(window, "自动推荐");
    recommend->click();
    until([&] { return recommend->isEnabled(); });
    require(width->value() == applied, "Immediate reconstruction and explicit recommendation disagree");

    auto *exclude = labeled<QPushButton>(window, "剔除当前帧");
    for (int i = 0; i < 15; ++i)
        exclude->click();
    require(!timer->isActive() && !scrub->isEnabled() && !stack->isEnabled() && !recommend->isEnabled() &&
                !labeled<QPushButton>(window, "自动测算场旋")->isEnabled(),
            "Excluding all frames left a pending recommendation or an actionable stage");
    automatic->setChecked(false);
    labeled<QPushButton>(window, "恢复全部")->click();
    auto *view = choice(window, "单帧原始 / 验色");
    if (!stack->isEnabled()) {
        align->click();
        until([&] { return stack->isEnabled(); });
    }
    view->setCurrentIndex(1);
    choice(window, "自动 (推荐)")->setCurrentText("64 × 64 px");
    require(view->currentText() == "单帧原始 / 验色" && !stack->isEnabled() && align->isEnabled(),
            "Changing AP size left a stale aligned preview or reconstruction enabled");
}
void checkCompactWorkflow(const QTemporaryDir &dir, bool transit) {
    const auto tag = transit ? QString("iss") : QString("planet");
    const auto source = dir.filePath(tag + ".ser");
    QFile file(source);
    require(file.open(QIODevice::WriteOnly), "Could not create compact SER");
    QByteArray header(178, 0);
    memcpy(header.data(), "LUCAM-RECORDER", 14);
    for (auto [offset, value] : {std::pair{18, 8}, {26, 240}, {30, 96}, {34, 8}, {38, 9}})
        qToLittleEndian<quint32>(value, header.data() + offset);
    file.write(header);
    for (int k = 0; k < 9; ++k) {
        QByteArray frame(240 * 96, 4);
        for (int y = 0; y < 96; ++y)
            for (int x = 0; x < 240; ++x) {
                const double u = x - (transit ? 32 + 22 * k : 120 + .25 * k), v = y - 48 - .2 * k;
                frame[240 * y + x] = char(4 + 180 * std::exp(-.05 * u * u - .013 * v * v));
            }
        file.write(frame);
    }
    file.close();
    AstroWindow window;
    window.show();
    auto *mode = choice(window, "月面 / 太阳表面 (多点地貌对齐 AP)");
    auto *scan = labeled<QPushButton>(window, "1. 扫描并提取帧");
    auto *align = labeled<QPushButton>(window, "2. 亚像素配准与质量评分");
    auto *stack = labeled<QPushButton>(window, "3. 执行 Drizzle 重建");
    auto *save = labeled<QPushButton>(window, "导出结果文件…");
    mode->setCurrentIndex(transit ? 2 : 0);
    window.openSource(source);
    until([&] { return scan->isEnabled(); });
    require(!choice(window, "自动检测 (推荐)")->isVisible(), "Lunar filter visible on a compact target");
    scan->click();
    until([&] { return align->isEnabled(); });
    align->click();
    until([&] { return stack->isEnabled(); });
    stack->click();
    until([&] { return save->isEnabled(); });
    const auto path = dir.filePath(tag + ".fit");
    exportThroughDialog(window, path);
    QFile fits(path);
    require(fits.open(QIODevice::ReadOnly), "Missing compact FITS");
    auto cards = fits.read(2880);
    require(cards.contains(transit ? "DRZMODE = 'TRANSIT'" : "DRZMODE = 'PLANET'") &&
                !cards.contains("DRZGRID") && cards.contains("BAYERIN"),
            "Wrong compact FITS metadata");
}
} // namespace

int main(int argc, char **argv) {
    QApplication::setAttribute(Qt::AA_DontUseNativeDialogs);
    QApplication app(argc, argv);
    app.setApplicationName("AstroDrizzle Studio");
    app.setApplicationVersion(QStringLiteral(ASTRODRIZZLE_VERSION));
#ifdef Q_OS_WIN
    app.setStyle("Fusion");
#endif
    try {
        checkComparisonCanvas();
        QFile sheet(":/ui/theme.qss");
        require(sheet.open(QIODevice::ReadOnly), "Could not load the application theme");
        app.setStyleSheet(QString::fromUtf8(sheet.readAll()));
        QTemporaryDir dir;
        require(dir.isValid(), "Could not create test directory");
        app.setOrganizationName("AstroDrizzleTests");
        QSettings::setDefaultFormat(QSettings::IniFormat);
        QSettings::setPath(QSettings::IniFormat, QSettings::UserScope, dir.path());
        checkFrameCachePicker(dir);
        checkCacheRecovery(dir);
        QString source = dir.filePath("moon.ser");
        if (argc == 2)
            source = QString::fromLocal8Bit(argv[1]);
        else
            makeLunarSer(source);
        AstroWindow window;
        window.resize(1512, 860);
        window.show();
        checkAbout(window);
#ifdef Q_OS_WIN
        require(window.findChild<QWidget *>("frameCachePicker"), "Missing Windows cache directory control");
#else
        require(!window.findChild<QWidget *>("frameCachePicker"), "Unexpected cache control outside Windows");
#endif
        if (argc != 2)
            checkExportFallback(window, dir);
        auto *psf = labeled<QLabel>(window, "BXT PSF 推荐 –");
#ifdef Q_OS_WIN
        if (QGuiApplication::platformName() == QStringLiteral("windows")) {
            BOOL dark = FALSE;
            const auto result = DwmGetWindowAttribute(reinterpret_cast<HWND>(window.winId()),
                                                      DWMWA_USE_IMMERSIVE_DARK_MODE, &dark, sizeof(dark));
            if (SUCCEEDED(result))
                require(dark, "Native title bar did not use the dark appearance");
        }
#endif
        auto *extract = labeled<QPushButton>(window, "1. 扫描并提取帧");
        auto *align = labeled<QPushButton>(window, "2. 亚像素配准与质量评分");
        auto *stack = labeled<QPushButton>(window, "3. 执行 Drizzle 重建");
        auto *cancel = labeled<QPushButton>(window, "取消");
        auto *save = labeled<QPushButton>(window, "导出结果文件…");
        require(!extract->isEnabled() && !stack->isEnabled(), "Empty session has actionable stages");
        if (argc == 2) {
            window.openSource(source);
        } else {
            // Opening a folder whose only observation is a video must offer that
            // recording, even when there are no usable FITS headers in the folder.
            auto *polling = new QTimer(&window);
            polling->setInterval(10);
            QObject::connect(polling, &QTimer::timeout, &window, [&, polling] {
                if (auto *dialog = qobject_cast<QFileDialog *>(QApplication::activeModalWidget())) {
                    polling->stop();
                    auto *edit = dialog->findChild<QLineEdit *>("fileNameEdit");
                    require(edit, "Video picker has no file entry");
                    edit->setText(QFileInfo(source).fileName());
                    QMetaObject::invokeMethod(dialog, "accept");
                }
            });
            polling->start();
            window.openSource(dir.path());
        }
        until([&] { return extract->isEnabled(); });
        astro::Frame sample;
        sample.raw = cv::Mat(8, 8, CV_32F);
        for (int y = 0; y < 8; y++)
            for (int x = 0; x < 8; x++)
                sample.raw.at<float>(y, x) = x + 2.f * y;
        astro::Settings displaySettings;
        displaySettings.pattern.clear();
        const astro::Point shifted(4.009, 4.014);
        auto plane = framePreview(sample, displaySettings, 1., &shifted).at(0);
        // A linear ramp has an analytic fractional-pixel translation.
        require(std::abs(plane.at<float>(1, 1) - 3.037) < 2e-6 && plane.at<float>(7, 7) == 0,
                "Aligned preview lost subpixel shift or boundary masking");
        sample.origin = {42, 80};
        const auto center = shifted + sample.origin;
        plane = framePreview(sample, displaySettings, 1., &center, 90.).at(0);
        require(std::abs(plane.at<float>(4, 5) - 10.037) < 2e-6, "Wrong preview rotation center or sign");
        // Expose known untagged raw AVI Bayer geometry used in the real-data benchmark.
        auto *mode = choice(window, "月面 / 太阳表面 (多点地貌对齐 AP)");
        mode->setCurrentIndex(1);
        if (argc == 2) {
            choice(window, "彩色 Bayer (OSC)")->setCurrentIndex(0);
            choice(window, "GRBG (PixInsight/Siril 显示序)")->setCurrentIndex(2);
        }
        labeled<QCheckBox>(window, "自动推荐保留比例")->setChecked(false);
        labeled<QCheckBox>(window, "配准/调参后自动推荐核参数")->setChecked(false);
        auto *counter = labeled<QLabel>(window, "未提取帧");
        const int reservedWidth = counter->minimumWidth();
        extract->click();
        require(cancel->isEnabled() && !align->isEnabled(), "Busy-state and cancellation unavailable");
        cancel->click();
        until([&] { return extract->isEnabled(); });
        require(!align->isEnabled(), "Cancelled extraction published a dataset");
        extract->click();
        until([&] { return align->isEnabled(); });
        auto *table = window.findChild<QTableView *>("frameList");
        require(table && table->model() && table->model()->rowCount() > 4, "Missing frame rows");
        require(counter->minimumWidth() == reservedWidth && counter->maximumWidth() == reservedWidth &&
                    QFontMetricsF(counter->font(), counter).horizontalAdvance(counter->text()) <= reservedWidth,
                "Playback counter width was not reserved before extraction");
        checkPlayback(window);
        checkWheelInput(window);
        labeled<QPushButton>(window, "剔除当前帧")->click();
        align->click();
        until([&] { return stack->isEnabled(); });
        labeled<QPushButton>(window, "恢复全部")->click();
        require(!stack->isEnabled(), "Restoring an unaligned frame left reconstruction enabled");
        align->click();
        until([&] { return stack->isEnabled(); });
        auto *view = choice(window, "单帧原始 / 验色");
        require(view->currentIndex() == 1, "Aligned view not selected");
        if (argc != 2)
            checkRankedPlayback(window);
        auto *keep = window.findChild<QSlider *>("keepSlider");
        require(keep, "Missing keep slider");
        auto *retain = keep->parentWidget();
        const int savedPercent = keep->value();
        keep->setSliderDown(true);
        keep->setSliderPosition(9);
        retain->layout()->activate();
        const QRect dragTrack = keep->geometry();
        keep->setSliderPosition(100);
        retain->layout()->activate();
        const QRect endTrack = keep->geometry();
        require(keep->value() == savedPercent, "Keep percentage committed during the drag");
        require(dragTrack == endTrack, "Keep percentage resized the track during a drag");
        keep->setSliderDown(false);
        require(keep->value() == 100, "The final keep percentage was not applied");
        keep->setValue(savedPercent);
        stack->click();
        until([&] { return save->isEnabled(); });
        require(view->currentIndex() == 0, "Result view not selected");
        const QString screenshot = qEnvironmentVariable("ASTRO_WINDOW_SCREENSHOT");
        if (!screenshot.isEmpty()) {
            // A 1920 x 1080 desktop at 150% has 1280 x 720 logical pixels.
            window.resize(1280, 720);
            app.processEvents();
            require(window.width() <= 1280, "Window exceeds a 1280 logical-pixel desktop");
            auto *track = window.findChild<QSlider *>("playbackSlider");
            require(track && track->isVisible() && track->width() >= 40, "Playback track is clipped");
            require(window.grab().save(screenshot), "Screenshot save failed");
        }
        for (int index : {1, 2, 3, 4})
            view->setCurrentIndex(index);
        labeled<QPushButton>(window, "▶")->click();
        auto *play = labeled<QPushButton>(window, "▶ 播放");
        play->click();
        require(play->text().contains("暂停"), "Playback did not start");
        play->click();
        exportThroughDialog(window, dir.filePath("stack.fit"));
        QFile fits(dir.filePath("stack.fit"));
        require(fits.open(QIODevice::ReadOnly), "Export missing");
        const auto header = fits.read(2880);
        require(header.contains("BITPIX  =                  -32") && header.contains("DRZSCALE") &&
                    header.contains("BAYERIN"),
                "FITS format or reconstruction metadata missing");
        fits.close();
        if (argc != 2)
            checkOverwrite(window, dir);
        exportThroughDialog(window, dir.filePath("stack.png"), ExportAction::Create,
                            argc == 2 ? dir.path() : dir.filePath("月面 结果"));
        require(!QImage(dir.filePath("stack.png")).isNull(), "PNG preview is unreadable");
        exportThroughDialog(window, dir.filePath("stack.tif"));
        QFile tiff(dir.filePath("stack.tif"));
        require(tiff.open(QIODevice::ReadOnly) && tiff.read(4) == QByteArray("II*\0", 4), "Bad TIFF");
        checkComboLabels(window);
        checkPreviewToolbar(window, psf);
        if (argc != 2) {
            checkPreviewBalance(window, dir);
            checkRotatingPlayback(window, dir);
            checkLunarSettings(window, dir);
            checkRepeatedAdvice(dir);
            checkImportCancellation(dir);
            checkPatternChange(dir);
            checkCompactWorkflow(dir, false);
            checkCompactWorkflow(dir, true);
        }
        checkExpandedSidebar(window, stack, save);
        std::puts("Qt workflow passed: source, cancel/retry, frame exclusion/restore, alignment, "
                  "reconstruction, playback, 5 previews and FITS/TIFF/PNG export.");
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "Window workflow failed: %s\n", e.what());
        return 1;
    }
}
