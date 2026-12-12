#include "window_view.hpp"
#include <QPainter>
#include <QPainterPath>
#include <QWheelEvent>
#include <algorithm>
#include <cmath>
#include <opencv2/imgproc.hpp>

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
int statStep(const cv::Mat &plane) {
    return plane.total() > 1000000 ? std::max(1, int(std::sqrt(plane.total() / 400000.0))) : 1;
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

std::array<double, 3> previewBalance(const astro::Image &image) {
    std::array<double, 3> wb{1, 1, 1};
    if (image.planes.size() != 3)
        return wb;
    const auto &p = image.planes;
    std::vector<float> sample;
    const int step = statStep(p[0]);
    for (int y = 0; y < p[0].rows; y += step)
        for (int x = 0; x < p[0].cols; x += step)
            sample.push_back((p[0].at<float>(y, x) + p[1].at<float>(y, x) + p[2].at<float>(y, x)) / 3);
    const double cut = std::max(quantile(sample, .988), 1e-5);
    std::array<double, 3> sum{};
    size_t count = 0;
    for (int y = 0; y < p[0].rows; y++) {
        const auto *r = p[0].ptr<float>(y), *g = p[1].ptr<float>(y), *b = p[2].ptr<float>(y);
        for (int x = 0; x < p[0].cols; x++)
            if ((r[x] + g[x] + b[x]) / 3 > cut) {
                sum[0] += r[x];
                sum[1] += g[x];
                sum[2] += b[x];
                count++;
            }
    }
    if (count)
        for (int c : {0, 2})
            wb[c] = std::clamp(sum[1] / std::max(1e-6 * count, sum[c]), .5, 2.);
    return wb;
}

std::vector<cv::Mat> framePreview(const astro::Frame &f, const astro::Settings &s, double rawMax,
                                  const astro::Point *alignment) {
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
        const astro::Point delta = f.origin + astro::Point(source.cols * .5, source.rows * .5) - *alignment;
        // Use the same fractional displacement as scientific registration. OpenCV's
        // standard affine resampler quantizes the displayed shift to 1/32 pixel.
        for (auto &p : planes) {
            if (!f.mask.empty())
                p.setTo(0, f.mask == 0);
            cv::Mat shifted = cv::Mat::zeros(p.size(), CV_32F);
            for (int y = 0; y < p.rows; y++) {
                float sy = float(y) - float(delta.y);
                if (sy < 0 || sy >= p.rows - 1)
                    continue;
                int iy = int(std::floor(sy));
                double wy = sy - iy;
                auto top = p.ptr<float>(iy), bottom = p.ptr<float>(iy + 1), dest = shifted.ptr<float>(y);
                for (int x = 0; x < p.cols; x++) {
                    float sx = float(x) - float(delta.x);
                    if (sx < 0 || sx >= p.cols - 1)
                        continue;
                    int ix = int(std::floor(sx));
                    double wx = sx - ix;
                    dest[x] = float((1 - wy) * (1 - wx) * top[ix] + (1 - wy) * wx * top[ix + 1] +
                                    wy * (1 - wx) * bottom[ix] + wy * wx * bottom[ix + 1]);
                }
            }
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

void FrameGraph::setData(const astro::Sequence *ds, const astro::Alignment *ar) {
    quality.clear();
    light.clear();
    sorted.clear();
    if (ds)
        for (size_t i = 0; i < ds->frames.size(); i++) {
            auto q = ar ? ar->scores.at(i) : ds->frames[i].lap;
            quality.push_back(q);
            light.push_back(ds->frames[i].flux);
            if (ds->frames[i].included)
                sorted.push_back(q);
        }
    std::sort(sorted.rbegin(), sorted.rend());
    update();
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
    auto curve = [&](const QRectF &region, const std::vector<double> &samples, const QColor &color) {
        if (samples.empty())
            return;
        const auto [lo, hi] = std::minmax_element(samples.begin(), samples.end());
        QPainterPath path;
        for (size_t i = 0; i < samples.size(); i++) {
            QPointF pos(region.left() + region.width() * i / std::max<size_t>(1, samples.size() - 1),
                        region.bottom() -
                            region.height() * (samples[i] - *lo) / std::max(1e-12, *hi - *lo));
            if (i == 0)
                path.moveTo(pos);
            else
                path.lineTo(pos);
        }
        p.setPen(QPen(color, 1.4));
        p.drawPath(path);
    };
    const QColor gold("#D0B68C"), blue("#51AADE"), text("#ABB4C4");
    const auto bounds = QRectF(rect()).adjusted(12, 8, -12, -10);
    const int line = p.fontMetrics().height();
    const double half = (bounds.width() - 28) * .5;
    const QRectF leftHeader(bounds.topLeft(), QSizeF(half, line));
    const QRectF rightHeader = leftHeader.translated(half + 28, 0);
    p.drawText(leftHeader, Qt::AlignLeft | Qt::AlignVCenter, "质量排序");
    p.drawText(rightHeader, Qt::AlignLeft | Qt::AlignVCenter, "时间轴");
    p.setPen(QColor("#70C6AC"));
    p.drawText(leftHeader, Qt::AlignRight | Qt::AlignVCenter, QString("保留 %1%").arg(keep));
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
    p.fillRect(QRectF(left.left(), left.top(), left.width() * keep / 100., left.height()),
               QColor(18, 102, 84, 80));
    curve(left, sorted, gold);
    curve(right, light, blue);
    curve(right, quality, gold);
}
