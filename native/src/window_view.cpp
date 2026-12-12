#include "window_view.hpp"
#include <QPainter>
#include <QPainterPath>
#include <QWheelEvent>
#include <algorithm>
#include <cmath>
#include <opencv2/imgproc.hpp>
#include <stdexcept>

namespace {
template <class T> double quantile(std::vector<T> &samples, double q) {
    if (samples.empty())
        return 0;
    const double x = (samples.size() - 1) * q;
    const auto i = size_t(x);
    auto lower = samples.begin() + i;
    std::nth_element(samples.begin(), lower, samples.end());
    const double a = *lower;
    return x == i ? a : a + (x - i) * (*std::min_element(lower + 1, samples.end()) - a);
}
} // namespace

astro::DisplayOptions displayOptions(int stretch, std::array<double, 3> wb) {
    static constexpr std::array<const char *, 5> names{"gamma", "arcsinh", "linear", "none", "extreme"};
    astro::DisplayOptions options;
    options.stretch = names.at(stretch);
    for (int c = 0; c < 3; c++)
        options.gains[c] = float(wb[c]);
    return options;
}
QImage stretchPreview(const std::vector<cv::Mat> &planes, int stretch, std::array<double, 3> wb) {
    return planes.empty() ? QImage{} : astro::renderPreview(planes, displayOptions(stretch, wb));
}

QImage weightPreview(const std::vector<cv::Mat> &weights) {
    double maximum = 1.e-6;
    for (const auto &plane : weights) {
        double peak;
        cv::minMaxLoc(plane, nullptr, &peak);
        maximum = std::max(maximum, peak);
    }
    const double gain = 1. / maximum;
    return stretchPreview(weights, 3, {gain, gain, gain});
}

std::optional<std::array<double, 3>> previewBalance(const std::vector<cv::Mat> &p) {
    if (p.size() != 3 || p.front().empty())
        return std::nullopt;
    // An odd stride visits all Bayer phases. Bound the work even for large Drizzle results.
    const int step = int(std::ceil(std::sqrt(p[0].total() / 400000.0))) | 1;
    const size_t samples = size_t(1 + (p[0].rows - 1) / step) * (1 + (p[0].cols - 1) / step);
    std::vector<float> levels;
    std::vector<cv::Vec3f> rgb;
    levels.reserve(samples);
    rgb.reserve(samples);
    for (int y = 0; y < p[0].rows; y += step) {
        const auto *r = p[0].ptr<float>(y), *g = p[1].ptr<float>(y), *b = p[2].ptr<float>(y);
        for (int x = 0; x < p[0].cols; x += step) {
            if (!(r[x] > 0 && g[x] > 0 && b[x] > 0 && r[x] < 1 && g[x] < 1 && b[x] < 1))
                continue;
            rgb.emplace_back(r[x], g[x], b[x]);
            levels.push_back(r[x] + g[x] + b[x]);
        }
    }
    if (levels.size() < 8)
        return std::nullopt;
    // Include flat highlights and reject isolated colour outliers using median ratios.
    const size_t rank = std::min(levels.size() - 8, size_t(.988 * levels.size()));
    std::nth_element(levels.begin(), levels.begin() + rank, levels.end());
    const float cut = std::max(levels[rank], 3e-5f);
    std::vector<double> red, blue;
    for (const auto &v : rgb)
        if (v[0] + v[1] + v[2] >= cut) {
            red.push_back(double(v[1]) / v[0]);
            blue.push_back(double(v[1]) / v[2]);
        }
    if (red.size() < 8)
        return std::nullopt;
    return std::array<double, 3>{std::clamp(quantile(red, .5), .25, 4.), 1.,
                                 std::clamp(quantile(blue, .5), .25, 4.)};
}

std::vector<cv::Mat> framePreview(const astro::Frame &f, const astro::Settings &s, double rawMax,
                                  const astro::Point *alignment, double correctionDegrees) {
    std::vector<cv::Mat> planes;
    if (f.raw.empty())
        return planes;
    cv::Mat source;
    f.raw.convertTo(source, CV_32F, 1. / rawMax);
    if (source.channels() == 3) {
        cv::split(source, planes);
        for (int c = 0; c < 3; c++)
            cv::max(planes[c] - f.rgbBackground[c] / rawMax, 0, planes[c]);
    } else {
        double bg = 0;
        for (double v : f.background)
            bg += v;
        bg = s.pattern.empty() ? f.background[0] : bg * .25;
        cv::max(source - bg / rawMax, 0, source);
        if (s.pattern.empty())
            planes.push_back(source);
        else {
            const cv::Mat rb(cv::Matx33f(.25f, .5f, .25f, .5f, 1.f, .5f, .25f, .5f, .25f));
            const cv::Mat g(cv::Matx33f(0, .25f, 0, .25f, 1, .25f, 0, .25f, 0));
            for (char name : std::string("RGB")) {
                cv::Mat sparse = cv::Mat::zeros(source.size(), CV_32F);
                for (int y = 0; y < source.rows; y++) {
                    const float *src = source.ptr<float>(y);
                    float *dst = sparse.ptr<float>(y);
                    for (int parity = 0; parity < 2; parity++) {
                        const int site = ((y + int(f.origin.y)) & 1) * 2 + ((parity + int(f.origin.x)) & 1);
                        if (s.pattern[site] == name)
                            for (int x = parity; x < source.cols; x += 2)
                                dst[x] = src[x];
                    }
                }
                cv::Mat plane;
                cv::filter2D(sparse, plane, -1, name == 'G' ? g : rb, {-1, -1}, 0, cv::BORDER_REPLICATE);
                planes.push_back(plane);
            }
        }
    }
    if (alignment) {
        if (!std::isfinite(correctionDegrees))
            throw std::invalid_argument("当前帧的消旋角度无效");
        const astro::Point center = *alignment - f.origin;
        const double radians = correctionDegrees * (CV_PI / 180.);
        const double co = std::cos(radians), si = std::sin(radians);
        // Invert the forward projection about the registered center in a single
        // interpolation. Standard warpAffine rounds the sampling phase to 1/32 px.
        for (auto &p : planes) {
            if (!f.mask.empty())
                p.setTo(0, f.mask == 0);
            cv::Mat shifted = cv::Mat::zeros(p.size(), CV_32F);
            cv::parallel_for_(cv::Range(0, p.rows), [&](const cv::Range &range) {
                for (int y = range.start; y < range.end; ++y) {
                    const double dy = y - p.rows * .5;
                    const double x0 = center.x + si * dy - co * (p.cols * .5);
                    const double y0 = center.y + co * dy + si * (p.cols * .5);
                    auto *dest = shifted.ptr<float>(y);
                    for (int x = 0; x < p.cols; x++) {
                        const double sx = x0 + co * x, sy = y0 - si * x;
                        if (sx < 0 || sx >= p.cols - 1 || sy < 0 || sy >= p.rows - 1)
                            continue;
                        const int ix = int(sx), iy = int(sy);
                        const double wx = sx - ix, wy = sy - iy;
                        const auto *a = p.ptr<float>(iy) + ix, *b = p.ptr<float>(iy + 1) + ix;
                        dest[x] = float((1 - wy) * ((1 - wx) * a[0] + wx * a[1]) +
                                        wy * ((1 - wx) * b[0] + wx * b[1]));
                    }
                }
            }, std::max(1., double(p.total()) / 65536.));
            p = std::move(shifted);
        }
    }
    return planes;
}

AstroCanvas::AstroCanvas(QWidget *parent) : QWidget(parent) {
    setMouseTracking(true);
    setMinimumSize(200, 120);
    setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Expanding);
}
void AstroCanvas::showImage(QImage next, std::vector<cv::Mat> data, bool reset, bool showCross,
                            std::vector<std::pair<QRectF, bool>> grid) {
    const bool resize = !singleFrame.isNull() || image.size() != next.size();
    singleFrame = {};
    comparedResult.reset();
    image = std::move(next);
    linear = std::move(data);
    boxes = std::move(grid);
    cross = showCross;
    if (reset || resize || fitted)
        fit();
    else {
        update();
        updateInfo();
    }
}
namespace {
constexpr int divider = 4;
}
QSizeF AstroCanvas::contentSize() const {
    return {singleFrame.isNull() ? double(image.width()) : 2. * image.width() + divider,
            double(image.height())};
}
void AstroCanvas::showComparison(QImage single, const std::shared_ptr<astro::Image> &result, double scale,
                                 int stretch, std::array<double, 3> balance, bool reset) {
    const auto previous = contentSize();
    const bool reuse = comparedResult.lock() == result && comparedBalance == balance &&
                       comparedStretch == stretch;
    if (!reuse) {
        image = stretchPreview(result->planes, stretch, balance);
        comparedResult = result;
        comparedBalance = balance;
        comparedStretch = stretch;
    }
    singleFrame = std::move(single);
    singleScale = scale;
    boxes.clear();
    linear.clear();
    cross = false;
    if (reset || previous != contentSize())
        return fit();
    if (reuse) {
        const QRectF left(offset, QSizeF(image.size()) * zoom);
        update(left.toAlignedRect().adjusted(-1, -1, 1, 1));
    } else {
        update();
    }
    updateInfo();
}
void AstroCanvas::fit() {
    fitted = true;
    if (!image.isNull()) {
        const auto size = contentSize();
        zoom = std::min(std::max(1, width() - 16) / size.width(),
                        std::max(1, height() - 16) / size.height());
        offset = QPointF((width() - zoom * size.width()) / 2, (height() - zoom * size.height()) / 2);
    }
    update();
    updateInfo();
}
void AstroCanvas::magnify(double scale) {
    if (image.isNull())
        return;
    fitted = false;
    zoom = scale;
    const auto size = contentSize();
    offset = QPointF((width() - zoom * size.width()) / 2, (height() - zoom * size.height()) / 2);
    update();
    updateInfo();
}
void AstroCanvas::paintEvent(QPaintEvent *) {
    QPainter p(this);
    p.fillRect(rect(), QColor("#0C0E12"));
    if (image.isNull())
        return;
    p.translate(offset);
    p.scale(zoom, zoom);
    if (singleFrame.isNull()) {
        p.drawImage(QPointF(0, 0), image);
    } else {
        const QRectF left(QPointF(), QSizeF(image.size()));
        const QSizeF scaled = QSizeF(singleFrame.size()) * singleScale;
        QRectF dest(QPointF(), scaled);
        dest.moveCenter(left.center());
        p.save();
        p.setClipRect(left);
        p.fillRect(left, Qt::black);
        p.drawImage(dest, singleFrame);
        p.restore();
        p.fillRect(QRect(image.width(), 0, divider, image.height()), QColor(70, 70, 70));
        p.drawImage(QPointF(image.width() + divider, 0), image);
    }
    QPen pen(QColor("#343B4B"));
    pen.setCosmetic(true);
    p.setPen(pen);
    p.drawRect(QRectF(QPointF(), contentSize()));
    p.setClipRect(QRectF(0, 0, image.width(), image.height()));
    for (const auto &[area, tex] : boxes) {
        pen.setColor(tex ? QColor(55, 224, 118, 150) : QColor(255, 190, 77, 130));
        p.setPen(pen);
        p.drawRect(area);
    }
    if (cross) {
        pen.setColor(QColor(211, 180, 120, 165));
        pen.setStyle(Qt::DashLine);
        p.setPen(pen);
        p.drawLine(QPointF(image.width() * .5, 0), QPointF(image.width() * .5, image.height()));
        p.drawLine(QPointF(0, image.height() * .5), QPointF(image.width(), image.height() * .5));
    }
}
void AstroCanvas::resizeEvent(QResizeEvent *) {
    if (fitted)
        fit();
}
void AstroCanvas::wheelEvent(QWheelEvent *e) {
    if (image.isNull())
        return;
    const auto pivot = e->position(), pos = (pivot - offset) / zoom;
    const auto steps = e->angleDelta().y() ? e->angleDelta().y() / 120. : e->pixelDelta().y() / 40.;
    if (steps == 0) {
        e->ignore();
        return;
    }
    fitted = false;
    zoom = std::clamp(zoom * std::pow(1.2, steps), .015625, 64.);
    offset = pivot - pos * zoom;
    update();
    updateInfo(pivot);
    e->accept();
}
void AstroCanvas::mouseDoubleClickEvent(QMouseEvent *) { fit(); }
void AstroCanvas::mousePressEvent(QMouseEvent *e) {
    if (e->button() == Qt::LeftButton)
        drag = e->position();
}
void AstroCanvas::mouseReleaseEvent(QMouseEvent *) { drag.reset(); }
void AstroCanvas::mouseMoveEvent(QMouseEvent *e) {
    if (drag) {
        fitted = false;
        offset += e->position() - *drag;
        drag = e->position();
        update();
    }
    updateInfo(e->position());
}
void AstroCanvas::leaveEvent(QEvent *) { updateInfo(); }
void AstroCanvas::updateInfo(std::optional<QPointF> cursor) {
    if (!info)
        return;
    QString text = QString("缩放 %1%").arg(qRound(zoom * 100));
    if (cursor && !linear.empty()) {
        const auto pos = (*cursor - offset) / zoom;
        const int x = int(std::floor(pos.x())), y = int(std::floor(pos.y()));
        if (x >= 0 && y >= 0 && x < linear[0].cols && y < linear[0].rows) {
            QStringList levels;
            for (const auto &p : linear)
                levels << QString::number(p.at<float>(y, x), 'f', 4);
            info(text + QString("  |  (%1, %2)  %3").arg(x).arg(y).arg(levels.join(", ")));
            return;
        }
    }
    info(text + "  |  滚轮缩放，拖拽平移，双击适应窗口");
}

void FrameListModel::resetFrames(std::shared_ptr<const astro::Sequence> seq,
                                 std::shared_ptr<const astro::Alignment> ar,
                                 const std::vector<int> &qualityOrder, bool byQuality) {
    beginResetModel();
    frames = std::move(seq);
    alignment = std::move(ar);
    order.clear();
    rows.clear();
    if (byQuality) {
        order = qualityOrder;
        rows.resize(order.size());
        for (int row = 0; row < int(order.size()); ++row)
            rows[order[row]] = row;
    }
    endResetModel();
}
int FrameListModel::rowCount(const QModelIndex &parent) const {
    return parent.isValid() || !frames ? 0 : int(frames->frames.size());
}
QVariant FrameListModel::headerData(int section, Qt::Orientation orientation, int role) const {
    if (orientation == Qt::Horizontal && role == Qt::DisplayRole && section >= 0 && section < columnCount()) {
        static const QStringList headers{"帧号", "文件名 / 帧号", "总通量", "锐度评分", "状态"};
        return headers[section];
    }
    return QAbstractTableModel::headerData(section, orientation, role);
}
QVariant FrameListModel::data(const QModelIndex &index, int role) const {
    if (!index.isValid() || index.row() >= rowCount())
        return {};
    const int k = frameAt(index.row());
    if (role == Qt::UserRole)
        return k;
    if (role != Qt::DisplayRole)
        return {};
    const auto &frame = frames->frames[k];
    switch (index.column()) {
    case 0: return k + 1;
    case 1: return frame.name;
    case 2: return QString::number(frame.flux, 'f', 0);
    case 3: return QString::number(alignment ? alignment->scores.at(k) : frame.lap, 'f', 3);
    case 4: return frame.included ? QStringLiteral("保留") : QStringLiteral("剔除");
    default: return {};
    }
}

void FrameGraph::setData(const astro::Sequence *ds, const astro::Alignment *ar) {
    quality.clear();
    light.clear();
    sorted.clear();
    order.clear();
    rank.assign(ds ? ds->frames.size() : 0, -1);
    curves = {};
    if (current >= int(rank.size()))
        current = -1;
    for (int i = 0; i < int(rank.size()); ++i) {
        quality.push_back(ar ? ar->scores.at(i) : ds->frames[i].lap);
        light.push_back(ds->frames[i].flux);
        order.push_back(i);
    }
    // retainTopFrames takes the tail of a stable ascending sort, so later frames win ties.
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return quality[a] < quality[b]; });
    std::reverse(order.begin(), order.end());
    for (int i : order)
        if (ds->frames[i].included) {
            rank[i] = includedCount();
            sorted.push_back(quality[i]);
        }
    for (auto *series : {&quality, &light, &sorted}) {
        if (series->empty())
            continue;
        const auto [lo, hi] = std::minmax_element(series->begin(), series->end());
        const double base = *lo, range = std::max(1e-12, *hi - base);
        for (double &v : *series)
            v = (v - base) / range;
    }
    update();
}
void FrameGraph::setCurrentFrame(int frame) {
    const int next = frame >= 0 && frame < int(rank.size()) ? frame : -1;
    if (current != next) {
        current = next;
        update();
    }
}
void FrameGraph::setKeep(int percent) {
    if (keep != percent) {
        keep = percent;
        update();
    }
}
void FrameGraph::paintEvent(QPaintEvent *) {
    QPainter p(this);
    p.setRenderHint(QPainter::Antialiasing);
    p.setPen(QColor("#A8B5C9"));
    if (quality.empty()) {
        p.drawText(rect(), Qt::AlignCenter, "提取帧后显示质量与光度曲线");
        return;
    }
    const QColor gold("#D0B68C"), blue("#51AADE"), text("#ABB4C4");
    const auto bounds = QRectF(rect()).adjusted(12, 8, -12, -10);
    const int line = p.fontMetrics().height();
    const double half = (bounds.width() - 28) * .5;
    const QRectF leftHeader(bounds.topLeft(), QSizeF(half, line));
    const QRectF rightHeader = leftHeader.translated(half + 28, 0);
    const QString retained = QString("保留 %1%").arg(keep);
    p.setPen(QColor("#70C6AC"));
    p.drawText(leftHeader, Qt::AlignRight | Qt::AlignVCenter, retained);
    double x = rightHeader.right();
    auto legend = [&](const QString &name, const QColor &color) {
        const double width = p.fontMetrics().horizontalAdvance(name);
        x -= width;
        p.setPen(text);
        p.drawText(QRectF(x, bounds.top(), width, line), Qt::AlignVCenter | Qt::AlignRight, name);
        p.setPen(QPen(color, 2));
        p.drawLine(QPointF(x - 19, rightHeader.center().y()), QPointF(x - 6, rightHeader.center().y()));
        x -= 34;
    };
    legend("光度", blue);
    legend("锐度", gold);
    auto heading = [&](QRectF area, double limit, const QString &title, const QString &position) {
        area.setRight(limit - 8);
        if (area.width() <= 0)
            return;
        const int titleWidth = p.fontMetrics().horizontalAdvance(title) + 12;
        if (position.isEmpty() || area.width() >= titleWidth + p.fontMetrics().horizontalAdvance(position)) {
            p.setPen(text);
            p.drawText(area, Qt::AlignLeft | Qt::AlignVCenter, title);
            area.setLeft(area.left() + titleWidth);
        }
        if (!position.isEmpty() && area.width() > 0) {
            p.setPen(Qt::white);
            p.drawText(area, Qt::AlignLeft | Qt::AlignVCenter,
                       p.fontMetrics().elidedText(position, Qt::ElideRight, int(area.width())));
        }
    };
    const int r = currentRank();
    QString place;
    if (current >= 0)
        place = r >= 0 ? QString("第 %1/%2 名").arg(r + 1).arg(includedCount()) : QString("已剔除");
    heading(leftHeader, leftHeader.right() - p.fontMetrics().horizontalAdvance(retained), "质量排序", place);
    heading(rightHeader, x, "时间轴", current >= 0 ? QString("帧 #%1").arg(current + 1) : QString());
    const QRectF left(bounds.left(), leftHeader.bottom() + 8, half, bounds.height() - line - 8);
    const QRectF right = left.translated(half + 28, 0);
    for (const auto &area : {left, right}) {
        p.fillRect(area, QColor("#12151B"));
        p.setPen(QPen(QColor("#2A303D"), 1, Qt::DashLine));
        for (int i = 1; i <= 3; i++) {
            const auto y = area.top() + area.height() * i / 4.;
            p.drawLine(QPointF(area.left(), y), QPointF(area.right(), y));
        }
    }
    const int selected = astro::retainedFrameCount(includedCount(), keep / 100.);
    if (selected > 0) {
        // Place the cutoff between adjacent samples, even for very short sequences.
        const double fraction = selected == includedCount() ? 1. : (selected - .5) / (includedCount() - 1);
        p.fillRect(QRectF(left.left(), left.top(), left.width() * fraction, left.height()),
                   QColor(18, 102, 84, 80));
    }
    auto point = [](const QRectF &area, const std::vector<double> &samples, int i) {
        const double u = samples.size() == 1 ? .5 : double(i) / (samples.size() - 1);
        return QPointF(area.left() + area.width() * u, area.bottom() - area.height() * samples[i]);
    };
    // Playback only moves the markers. Rasterize the three full traces once per layout/data change.
    if (curves.isNull() || cachedPlot != left || curves.devicePixelRatio() != devicePixelRatioF()) {
        cachedPlot = left;
        curves = QImage(size() * devicePixelRatioF(), QImage::Format_ARGB32_Premultiplied);
        curves.setDevicePixelRatio(devicePixelRatioF());
        curves.fill(Qt::transparent);
        QPainter traces(&curves);
        traces.setRenderHint(QPainter::Antialiasing);
        auto curve = [&](const QRectF &area, const std::vector<double> &samples, const QColor &color) {
            if (samples.empty())
                return;
            traces.setPen(QPen(color, 1.4));
            QPainterPath path(point(area, samples, 0));
            for (int i = 1; i < int(samples.size()); ++i)
                path.lineTo(point(area, samples, i));
            traces.drawPath(path);
        };
        curve(left, sorted, gold);
        curve(right, light, blue);
        curve(right, quality, gold);
    }
    p.drawImage(QPointF(), curves);
    auto mark = [&](const QRectF &area, QPointF pos) {
        p.setPen(QPen(QColor(240, 247, 255, 180), 1));
        p.drawLine(QPointF(pos.x(), area.top()), QPointF(pos.x(), area.bottom()));
        p.setPen(QPen(QColor("#12151B"), 1.4));
        p.setBrush(Qt::white);
        p.drawEllipse(pos, 4, 4);
    };
    if (r >= 0)
        mark(left, point(left, sorted, r));
    if (current >= 0) {
        mark(right, point(right, quality, current));
        p.setBrush(blue);
        p.drawEllipse(point(right, light, current), 3, 3);
    }
}
