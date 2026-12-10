#include "analysis.hpp"
#include "compact.hpp"
#include "math.hpp"
#include <limits>

namespace astro {
double altAzRate(double lat, double alt, double az) {
    double cosAlt = std::cos(alt * pi / 180.);
    if (std::abs(cosAlt) < 1.e-3)
        cosAlt = std::copysign(.001, cosAlt);
    return .25068 * std::cos(lat * pi / 180.) * std::cos(az * pi / 180.) / cosAlt;
}
namespace {
constexpr int size = 256;
constexpr double center = size * .5;
struct Stack {
    cv::Mat1d image, valid;
};
double bilinear(const cv::Mat1d &m, double x, double y) {
    x = std::clamp(x, 0., double(m.cols - 1));
    y = std::clamp(y, 0., double(m.rows - 1));
    int ix = int(x), iy = int(y), jx = std::min(ix + 1, m.cols - 1), jy = std::min(iy + 1, m.rows - 1);
    double u = x - ix, v = y - iy;
    return (1 - u) * (1 - v) * m(iy, ix) + u * (1 - v) * m(iy, jx) + (1 - u) * v * m(jy, ix) +
           u * v * m(jy, jx);
}
Stack lunarStack(const Sequence &data, const Alignment &alignment, const std::vector<int> &frames,
                 bool color, const Progress &progress) {
    cv::Size dim = data.frames.front().raw.size();
    double rawStep = std::max(.5, std::max(dim.width, dim.height) / (.86 * size));
    int bin = std::max(1, int(rawStep));
    if (color)
        bin = std::max(2, bin / 2 * 2);
    if (std::min(dim.width, dim.height) / bin < 2)
        bin = color ? 2 : 1;
    Stack stack{cv::Mat1d::zeros(size, size), cv::Mat1d::zeros(size, size)};
    for (int k : frames) {
        report(progress, 20, QStringLiteral("构建月面首尾子堆栈"));
        cv::Mat plane = binMean(data.frames[k].raw, bin, false);
        cv::Mat1d raw;
        plane.convertTo(raw, CV_64F);
        Point offset = alignment.shifts[k] - data.frames[k].origin - Point((bin - 1) * .5, (bin - 1) * .5);
        double alpha = std::max(.001, alignment.alphas[k]);
        for (int y = 0; y < size; y++) {
            double yy = ((y - center) * rawStep + offset.y) / bin;
            if (yy < 0 || yy > raw.rows - 1)
                continue;
            for (int x = 0; x < size; x++) {
                double xx = ((x - center) * rawStep + offset.x) / bin;
                if (xx < 0 || xx > raw.cols - 1)
                    continue;
                stack.image(y, x) += bilinear(raw, xx, yy) / alpha;
                stack.valid(y, x)++;
            }
        }
    }
    std::vector<double> covered;
    for (int y = 0; y < size; y++)
        for (int x = 0; x < size; x++)
            if (stack.valid(y, x) > 0) {
                stack.image(y, x) /= stack.valid(y, x);
                stack.valid(y, x) = 1;
                covered.push_back(stack.image(y, x));
            }
    if (!covered.empty()) {
        double floor = percentile(std::move(covered), .1);
        for (int y = 0; y < size; y++)
            for (int x = 0; x < size; x++)
                if (stack.valid(y, x))
                    stack.image(y, x) -= floor;
    }
    return stack;
}
Stack compactStack(const Sequence &data, const Alignment &alignment, const std::vector<int> &frames,
                   Settings s, const Progress &progress) {
    // Frame contains reference-counted cv::Mat views. Copying the selector leaves raw storage shared.
    Sequence subset = data;
    for (auto &frame : subset.frames)
        frame.included = false;
    for (int k : frames)
        subset.frames[k].included = true;
    s.scale = 2;
    s.keep = 1;
    s.outputSize = {size, size};
    s.kernel = "gaussian";
    s.kernelWidth = .45;
    s.normalize = true;
    s.qualityWeights = false;
    s.rotationRate = 0;
    s.epochOffset = 0;
    s.correctColor = !s.pattern.empty();
    s.preserveDetail = false;
    s.smoothChroma = false;
    auto result = projectCompact(subset, alignment, s, progress);
    cv::Mat1d luminance = cv::Mat1d::zeros(size, size);
    for (const auto &p : result.planes) {
        cv::Mat plane;
        p.convertTo(plane, CV_64F);
        luminance += plane;
    }
    luminance /= double(result.planes.size());
    return {luminance, cv::Mat1d::ones(size, size)};
}
struct Sample {
    double a, b, x, y;
};
struct Fit {
    const Stack &late;
    bool isLunar;
    std::vector<Point> pts;
    std::vector<double> values;
    template <typename F> void each(double angle, Point off, F accept) const {
        double rad = angle * pi / 180, c = std::cos(rad), s = std::sin(rad);
        for (size_t i = 0; i < pts.size(); i++) {
            double x = center + c * pts[i].x - s * pts[i].y + off.x,
                   y = center + s * pts[i].x + c * pts[i].y + off.y;
            if (isLunar &&
                (x < 0 || y < 0 || x > size - 1 || y > size - 1 || bilinear(late.valid, x, y) <= .999))
                continue;
            accept(Sample{values[i], bilinear(late.image, x, y), x, y});
        }
    }
    double score(double angle, Point off) const {
        double a = 0, b = 0, aa = 0, bb = 0, ab = 0;
        int n = 0;
        each(angle, off, [&](Sample v) {
            a += v.a;
            b += v.b;
            aa += v.a * v.a;
            bb += v.b * v.b;
            ab += v.a * v.b;
            ++n;
        });
        if (n < 30)
            return -std::numeric_limits<double>::infinity();
        double denom = std::sqrt(std::max(0., (aa - a * a / n) * (bb - b * b / n)));
        return denom > 1e-12 ? (ab - a * b / n) / denom : -std::numeric_limits<double>::infinity();
    }
};
} // namespace
RotationEstimate estimateRotation(const Sequence &data, const Alignment &alignment,
                                  const Settings &settings, const Progress &progress) {
    std::vector<int> order;
    for (size_t k = 0; k < data.frames.size(); k++)
        if (data.frames[k].included)
            order.push_back(int(k));
    if (order.size() < 16)
        return {0, 0, 0, 1, false, QStringLiteral("帧数不足，跳过场旋测算")};
    std::stable_sort(order.begin(), order.end(),
                     [&](int a, int b) { return data.frames[a].seconds < data.frames[b].seconds; });
    double duration = data.frames[order.back()].seconds - data.frames[order.front()].seconds;
    if (duration < 2)
        return {0, 0, duration, 1, false, QStringLiteral("拍摄时长不足 2 秒")};
    int quarter = std::max(8, int(order.size() / 4));
    bool lunar = settings.mode == Mode::Lunar,
         color = !settings.pattern.empty() && data.frames.front().raw.channels() == 1;
    int count = lunar ? std::min(24, quarter) : quarter;
    std::vector<int> early(count), late(count);
    double dt = 0;
    for (int i = 0; i < count; i++) {
        int j = int(std::nearbyint(i * (quarter - 1.) / (count - 1)));
        early[i] = order[j];
        late[i] = order[order.size() - quarter + j];
        dt += data.frames[late[i]].seconds - data.frames[early[i]].seconds;
    }
    dt /= 60 * count;
    if (dt <= 0)
        return {0, 0, duration, 0, false, QStringLiteral("首尾堆栈时间跨度不足")};
    auto stack = [&](const std::vector<int> &frames) {
        return lunar ? lunarStack(data, alignment, frames, color, progress)
                     : compactStack(data, alignment, frames, settings, progress);
    };
    auto first = stack(early), last = stack(late);
    double ep, lp;
    cv::minMaxLoc(first.image, nullptr, &ep);
    cv::minMaxLoc(last.image, nullptr, &lp);
    double peak = std::max({ep, lp, 1.e-6});
    Fit fit{last, lunar, {}, {}};
    for (int pass = 0; pass < 2; pass++) {
        fit.pts.clear();
        fit.values.clear();
        for (int y = 0; y < size; y++)
            for (int x = 0; x < size; x++) {
                double r = std::hypot(x - center, y - center);
                if (!first.valid(y, x) || (pass == 0 ? (r < 8 || r > size * .46) : r < 4))
                    continue;
                if (std::max(first.image(y, x), last.image(y, x)) <= peak * (pass ? .01 : .004))
                    continue;
                fit.pts.push_back({x - center, y - center});
                fit.values.push_back(std::sqrt(std::max(0., first.image(y, x))));
            }
        if (fit.pts.size() >= 30)
            break;
    }
    cv::max(last.image, 0, last.image);
    cv::sqrt(last.image, last.image);
    double maximum = std::min(180., 15. * dt), range = std::min(5., maximum), best = 0,
           corr = -std::numeric_limits<double>::infinity();
    auto search = [&](double lo, double hi, int intervals) {
        for (int i = 0; i <= intervals; i++) {
            if (i % 16 == 0)
                report(progress, 68, QStringLiteral("拟合首尾帧旋转角度"));
            double a = lo + (hi - lo) * i / intervals, v = fit.score(a, {});
            if (v > corr) {
                corr = v;
                best = a;
            }
        }
    };
    while (true) {
        int n = std::max(20, int(std::ceil(2 * range / (range <= 5 ? .05 : .2))));
        search(-range, range, n);
        if (range >= maximum || range - std::abs(best) > 2 * range / n)
            break;
        range = std::min(2 * range, maximum);
    }
    if (!std::isfinite(corr))
        return {0, 0, duration, 0, false, QStringLiteral("首尾堆栈的共同纹理不足")};
    search(std::max(-maximum, best - .25), std::min(maximum, best + .25), 50);
    if (lunar) {
        cv::Mat1d gx(size, size), gy(size, size);
        for (int y = 0; y < size; y++)
            for (int x = 0; x < size; x++) {
                int l = std::max(0, x - 1), r = std::min(size - 1, x + 1), t = std::max(0, y - 1),
                    b = std::min(size - 1, y + 1);
                gx(y, x) = (last.image(y, r) - last.image(y, l)) / (r - l);
                gy(y, x) = (last.image(b, x) - last.image(t, x)) / (b - t);
            }
        Point offset{};
        for (int i = 0; i < 10; i++) {
            report(progress, 90, QStringLiteral("精修场旋与残余平移"));
            std::vector<Sample> rows;
            double a = 0, b = 0;
            fit.each(best, offset, [&](Sample v) {
                rows.push_back(v);
                a += v.a;
                b += v.b;
            });
            if (rows.size() < 30)
                break;
            a /= rows.size();
            b /= rows.size();
            double ab = 0, bb = 0;
            for (auto v : rows) {
                ab += (v.a - a) * (v.b - b);
                bb += (v.b - b) * (v.b - b);
            }
            if (bb <= 1.e-12)
                break;
            double gain = ab / bb;
            cv::Mat1d jac(int(rows.size()), 5), res(int(rows.size()), 1), delta;
            for (size_t j = 0; j < rows.size(); j++) {
                auto v = rows[j];
                double dx = gain * bilinear(gx, v.x, v.y), dy = gain * bilinear(gy, v.x, v.y);
                auto *row = jac.ptr<double>(int(j));
                row[0] = dy * (v.x - center - offset.x) - dx * (v.y - center - offset.y);
                row[1] = dx;
                row[2] = dy;
                row[3] = v.b - b;
                row[4] = 1;
                res(int(j)) = (v.a - a) - gain * (v.b - b);
            }
            if (!cv::solve(jac, res, delta, cv::DECOMP_SVD))
                break;
            double da = std::clamp(delta(0) * 180 / pi, -.75, .75);
            Point dp{std::clamp(delta(1), -2., 2.), std::clamp(delta(2), -2., 2.)};
            bool improved = false;
            for (double step : {1., .5, .25}) {
                double angle = std::clamp(best + da * step, -maximum, maximum);
                Point next = offset + dp * step;
                double score = fit.score(angle, next);
                if (score > corr + 1.e-10) {
                    best = angle;
                    corr = score;
                    offset = next;
                    improved = true;
                    break;
                }
            }
            if (!improved || std::max({std::abs(da), std::abs(dp.x), std::abs(dp.y)}) < 1e-3)
                break;
        }
    }
    if (std::abs(best) >= maximum - 1e-6)
        return {0, 0, duration, corr, false, QStringLiteral("场旋估值到达自动搜索上限，请使用手动速率")};
    return {best / dt, best / dt * duration / 60,           duration, corr,
            true,      QStringLiteral("自动图像相关性测算")};
}
} // namespace astro
