#include "analysis.hpp"
#include "math.hpp"
#include <opencv2/imgproc.hpp>
#include <optional>
#include <set>

namespace astro {
namespace {
constexpr double sigmaToFwhm = 2.3548200450309493;
using Samples = std::vector<double>;
using Measurement = std::optional<double>;
double mean(const Samples &v) { return std::accumulate(v.begin(), v.end(), 0.0) / v.size(); }
double sd(const Samples &v) {
    double m = mean(v), a = 0;
    for (double x : v)
        a += (x - m) * (x - m);
    return std::sqrt(a / v.size());
}
double median(const Samples &v) { return percentile(v, .5); }
Samples smoothGradient(const Samples &v) {
    Samples g(v.size()), sm(v.size());
    g.front() = v[1] - v[0];
    g.back() = v.back() - v[v.size() - 2];
    for (size_t i = 1; i + 1 < v.size(); i++)
        g[i] = (v[i + 1] - v[i - 1]) * .5;
    for (size_t i = 0; i < v.size(); i++)
        sm[i] = g[i] * .5 + (i ? g[i - 1] * .25 : 0) + (i + 1 < v.size() ? g[i + 1] * .25 : 0);
    return sm;
}
Measurement fitEdge(const Samples &v, QString &detail, size_t count) {
    const int n = int(v.size()), mid = n / 2;
    const double avg = mean(v), var = cv::norm(v, cv::NORM_L2SQR) - n * avg * avg;
    if (var <= 1e-12)
        return {};
    auto error = [&](double sig) {
        double dot = 0, power = 0;
        // Both the centered erf grid and its discrete mean are symmetric.
        for (int i = 0; i < n; i++) {
            double model = std::erf((i - mid) * .25 / (std::sqrt(2.) * sig));
            dot += (v[i] - avg) * model;
            power += model * model;
        }
        return dot <= 0 ? var : var - dot * dot / power;
    };
    const double ratio = (std::sqrt(5.) - 1) * .5;
    double lo = .25, hi = mid * .125, l = hi - ratio * (hi - lo), r = lo + ratio * (hi - lo);
    double el = error(l), er = error(r);
    for (int j = 0; j < 24; j++) {
        if (el <= er) {
            hi = r;
            r = l;
            er = el;
            l = hi - ratio * (hi - lo);
            el = error(l);
        } else {
            lo = l;
            l = r;
            el = er;
            r = lo + ratio * (hi - lo);
            er = error(r);
        }
    }
    double sig = (lo + hi) / 2, width = sigmaToFwhm * sig;
    if (1 - error(sig) / var < .985)
        return {};
    auto g = smoothGradient(v);
    int win = std::min(mid, int(std::max(.75, sig) * 4)),
        peak = int(std::max_element(g.begin() + mid - win, g.begin() + mid + win + 1) - g.begin());
    double half = .5 * g[peak];
    int a = peak, b = peak;
    while (a > 0 && g[a] > half)
        a--;
    while (b < n - 1 && g[b] > half)
        b++;
    if (half <= 0 || a == 0 || b == n - 1)
        return {};
    double x0 = a + (half - g[a]) / (g[a + 1] - g[a]), x1 = b - (half - g[b]) / (g[b - 1] - g[b]);
    double measured = (x1 - x0) * .25;
    if (measured < .65 * width || measured > 1.45 * width)
        return {};
    detail = QStringLiteral("外缘 ESF 拟合（%1 条法线，双侧 LSF %2 px，R²=%3）")
                 .arg(count)
                 .arg(measured, 0, 'f', 2)
                 .arg(1 - error(sig) / var, 0, 'f', 4);
    return width;
}
double bicubic(const cv::Mat &src, double y, double x) {
    const int ix = int(std::floor(x)), iy = int(std::floor(y));
    auto weights = [](double t) {
        const double t2 = t * t, t3 = t2 * t;
        return std::array<double, 4>{-.5 * t + t2 - .5 * t3, 1 - 2.5 * t2 + 1.5 * t3,
                                     .5 * t + 2 * t2 - 1.5 * t3, -.5 * t2 + .5 * t3};
    };
    auto wx = weights(x - ix), wy = weights(y - iy);
    double out = 0;
    for (int j = 0; j < 4; j++) {
        auto *p = src.ptr<float>(std::clamp(iy + j - 1, 0, src.rows - 1));
        double row = 0;
        for (int i = 0; i < 4; i++)
            row += wx[i] * p[std::clamp(ix + i - 1, 0, src.cols - 1)];
        out += wy[j] * row;
    }
    return out;
}
Measurement limb(const cv::Mat &L, const cv::Mat &weight, double scale, QString &detail) {
    const int h = L.rows, w = L.cols;
    const double half = std::min(std::max(8., 7 * scale), std::min(h, w) / 6.);
    if (half < 5)
        return {};
    const int step = (std::max(w, h) + 1023) / 1024;
    cv::Mat coarse = L;
    if (step > 1) {
        coarse = cv::Mat((h + step - 1) / step, (w + step - 1) / step, CV_32F);
        cv::parallel_for_(cv::Range(0, coarse.rows), [&](const cv::Range &range) {
            for (int row = range.start; row < range.end; ++row) {
                const int y = row * step, rows = std::min(step, h - y);
                auto *dest = coarse.ptr<float>(row);
                for (int col = 0; col < coarse.cols; ++col) {
                    const int x = col * step, cols = std::min(step, w - x);
                    double sum = 0;
                    for (int dy = 0; dy < rows; ++dy) {
                        const auto *src = L.ptr<float>(y + dy) + x;
                        for (int dx = 0; dx < cols; ++dx)
                            sum += src[dx];
                    }
                    dest[col] = float(sum * (1. / (double(rows) * cols)));
                }
            }
        }, 8);
    }
    if (std::min(coarse.rows, coarse.cols) < 3)
        return {};
    Samples sample;
    sample.reserve(coarse.total());
    for (int y = 0; y < coarse.rows; ++y) {
        const float *row = coarse.ptr<float>(y);
        sample.insert(sample.end(), row, row + coarse.cols);
    }
    const double peak = *std::max_element(sample.begin(), sample.end());
    const double sky = percentile(sample, .1);
    const double span = std::max(percentile(std::move(sample), .995) - sky, .1 * (peak - sky));
    if (span <= 1e-9)
        return {};
    cv::Mat mask = coarse <= sky + .15 * span;
    // Flood all sky components touching the frame perimeter in one call.
    cv::Mat bordered;
    cv::copyMakeBorder(mask, bordered, 1, 1, 1, 1, cv::BORDER_CONSTANT, cv::Scalar(255));
    cv::floodFill(bordered, {0, 0}, cv::Scalar(128));
    cv::Mat background = (bordered(cv::Rect(1, 1, mask.cols, mask.rows)) == 128);
    if (!cv::countNonZero(background))
        return {};
    struct Edge {
        int x, y;
        double mag, nx, ny;
    };
    std::vector<Edge> candidates;
    double maxG = 0;
    for (int y = 1; y + 1 < coarse.rows; y++)
        for (int x = 1; x + 1 < coarse.cols; x++) {
            float gx = coarse.at<float>(y, x + 1) - coarse.at<float>(y, x - 1),
                  gy = coarse.at<float>(y + 1, x) - coarse.at<float>(y - 1, x);
            double g = std::hypot(gx, gy);
            maxG = std::max(maxG, g);
            if (g == 0)
                continue;
            double nx = gx / g, ny = gy / g, reach = std::max(1., half / step);
            int bx = std::clamp(int(std::nearbyint(x - reach * nx)), 0, coarse.cols - 1),
                by = std::clamp(int(std::nearbyint(y - reach * ny)), 0, coarse.rows - 1);
            if (background.at<uchar>(by, bx))
                candidates.push_back({x, y, g, nx, ny});
        }
    size_t count = std::min<size_t>(2000, candidates.size());
    std::partial_sort(candidates.begin(), candidates.begin() + count, candidates.end(),
                      [](const Edge &a, const Edge &b) { return a.mag > b.mag; });
    const double spacing = std::max(3 * scale, 2. * step), search = std::max(2., 1.5 * step);
    const int rad = int(std::ceil((half + search + 3) * 4)), inner = int(half * 4), n = 2 * inner + 1,
              tail = std::max(5, n / 7);
    std::set<std::pair<int, int>> occupied;
    std::vector<Samples> profiles;
    for (size_t k = 0; k < count && profiles.size() < 64; k++) {
        auto e = candidates[k];
        if (e.mag <= .12 * maxG)
            break;
        double ex = e.x * step + .5 * (step - 1), ey = e.y * step + .5 * (step - 1);
        std::pair<int, int> cell{int(ex / spacing), int(ey / spacing)};
        if (occupied.count(cell) || ex - rad * .25 * std::abs(e.nx) < 1 ||
            ey - rad * .25 * std::abs(e.ny) < 1 || ex + rad * .25 * std::abs(e.nx) >= w - 2 ||
            ey + rad * .25 * std::abs(e.ny) >= h - 2)
            continue;
        Samples probe(2 * rad + 1);
        for (int j = -rad; j <= rad; j++)
            probe[j + rad] = bicubic(L, ey + j * .25 * e.ny, ex + j * .25 * e.nx);
        auto g = smoothGradient(probe);
        int cut = int(search * 4);
        int peak = int(std::max_element(g.begin() + rad - cut, g.begin() + rad + cut + 1) - g.begin());
        Samples v(probe.begin() + peak - inner, probe.begin() + peak + inner + 1);
        Samples darkTail(v.begin(), v.begin() + tail), lightTail(v.end() - tail, v.end());
        const double dark = median(darkTail), light = median(lightTail), contrast = light - dark;
        if (contrast < .10 * span || dark > sky + .15 * span ||
            std::max(sd(darkTail), sd(lightTail)) > .12 * contrast)
            continue;
        int crossing = -1;
        double mid = (dark + light) * .5;
        for (int j = 0; j + 1 < n; j++)
            if (v[j] < mid && v[j + 1] >= mid &&
                (crossing < 0 || std::abs(j - inner) < std::abs(crossing - inner)))
                crossing = j;
        if (crossing < 0)
            continue;
        double delta = .25 * (crossing - inner + (mid - v[crossing]) / (v[crossing + 1] - v[crossing]));
        if (std::abs(delta) > 2)
            continue;
        bool skyTail = false, valid = true;
        for (int j = 0; j < n; j++) {
            double position = .25 * (peak - rad + j - inner) + delta, x = ex + position * e.nx,
                   y = ey + position * e.ny;
            if (j < tail && background.at<uchar>(int(y / step), int(x / step)))
                skyTail = true;
            int ix = int(std::floor(x)), iy = int(std::floor(y));
            if (!weight.empty()) {
                if (ix < 1 || iy < 1 || ix + 2 >= w || iy + 2 >= h) {
                    valid = false;
                    break;
                }
                for (int dy = -1; dy <= 2 && valid; dy++)
                    for (int dx = -1; dx <= 2; dx++)
                        if (weight.at<float>(iy + dy, ix + dx) <= 1.e-12) {
                            valid = false;
                            break;
                        }
            }
            if (!valid)
                break;
            v[j] = (bicubic(L, y, x) - dark) / contrast;
        }
        if (valid && skyTail) {
            occupied.insert(cell);
            profiles.push_back(std::move(v));
        }
    }
    if (profiles.size() < 12)
        return {};
    Samples v(n);
    for (int j = 0; j < n; j++) {
        Samples values;
        for (auto &p : profiles)
            values.push_back(p[j]);
        v[j] = median(values);
    }
    return fitEdge(v, detail, profiles.size());
}

struct Gaussian {
    double width, major, minor, x, y, amplitude, r2;
};
std::optional<Gaussian> fitPoint(const cv::Mat &src, double bg) {
    int r = src.rows / 2;
    double amp = src.at<double>(r, r) - bg, mass = 0, x0 = 0, y0 = 0;
    int count = 0;
    for (int y = -r; y <= r; y++)
        for (int x = -r; x <= r; x++) {
            double wt = src.at<double>(y + r, x + r) - bg;
            if (std::hypot(x, y) <= .65 * r && wt > .2 * amp) {
                mass += wt;
                x0 += wt * x;
                y0 += wt * y;
                count++;
            }
        }
    if (amp <= 0 || count < 4 || mass <= 1.e-18)
        return {};
    x0 /= mass;
    y0 /= mass;
    double sxx = 0, syy = 0;
    for (int y = -r; y <= r; y++)
        for (int x = -r; x <= r; x++) {
            double wt = src.at<double>(y + r, x + r) - bg;
            if (std::hypot(x, y) <= .65 * r && wt > .2 * amp) {
                sxx += wt * (x - x0) * (x - x0);
                syy += wt * (y - y0) * (y - y0);
            }
        }
    using Params = cv::Vec<double, 7>;
    Params p{amp, bg, x0, y0, 1 / std::max(.3, sxx / mass), 0., 1 / std::max(.3, syy / mass)};
    auto residual = [&](const Params &v, cv::Mat &J, cv::Mat &res, bool derivatives) {
        double cost = 0;
        for (int y = -r, i = 0; y <= r; y++)
            for (int x = -r; x <= r; x++, i++) {
                double dx = x - v[2], dy = y - v[3],
                       q = v[4] * dx * dx + 2 * v[5] * dx * dy + v[6] * dy * dy;
                double e = std::exp(-.5 * std::clamp(q, -50., 50.)), ae = v[0] * e,
                       d = src.at<double>(y + r, x + r) - ae - v[1];
                if (derivatives) {
                    double *j = J.ptr<double>(i);
                    j[0] = e;
                    j[1] = 1;
                    j[2] = ae * (v[4] * dx + v[5] * dy);
                    j[3] = ae * (v[5] * dx + v[6] * dy);
                    j[4] = -.5 * ae * dx * dx;
                    j[5] = -ae * dx * dy;
                    j[6] = -.5 * ae * dy * dy;
                    res.at<double>(i) = d;
                }
                cost += d * d;
            }
        return cost;
    };
    cv::Mat J(int(src.total()), 7, CV_64F), res(int(src.total()), 1, CV_64F), update;
    double lambda = .001;
    for (int i = 0; i < 25; i++) {
        double cost = residual(p, J, res, true);
        cv::Mat A = J.t() * J, rhs = J.t() * res;
        for (int j = 0; j < 7; j++)
            A.at<double>(j, j) += lambda * std::max(A.at<double>(j, j), 1e-6);
        if (!cv::solve(A, rhs, update))
            break;
        Params next = p;
        for (int j = 0; j < 7; j++)
            next[j] += update.at<double>(j);
        if (next[0] <= 0 || next[4] <= 1.e-4 || next[6] <= 1.e-4 ||
            next[4] * next[6] - next[5] * next[5] <= 1.e-6) {
            lambda *= 10;
            continue;
        }
        double nextCost = residual(next, J, res, false);
        if (nextCost < cost) {
            p = next;
            lambda = std::max(1.e-7, lambda * .3);
            if ((cost - nextCost) / std::max(cost, 1.e-18) < 1.e-8)
                break;
        } else
            lambda *= 5;
    }
    double halfTrace = .5 * (p[4] + p[6]), disc = std::hypot(.5 * (p[4] - p[6]), p[5]);
    if (halfTrace <= disc)
        return {};
    double major = sigmaToFwhm / std::sqrt(halfTrace - disc),
           minor = sigmaToFwhm / std::sqrt(halfTrace + disc);
    cv::Scalar av, sigma;
    cv::meanStdDev(src, av, sigma);
    return Gaussian{std::sqrt(major * minor),
                    major,
                    minor,
                    p[2],
                    p[3],
                    p[0],
                    1 - residual(p, J, res, false) / std::max(1.e-18, src.total() * sigma[0] * sigma[0])};
}

Measurement pointSource(const Image &image, double scale, QString &detail) {
    const cv::Mat &L = image.planes[image.planes.size() == 3 ? 1 : 0];
    cv::Rect roi(0, 0, L.cols, L.rows);
    if (L.total() > 2000000) {
        int stride = std::max(2, std::min(L.rows, L.cols) / 256);
        roi.width = std::min(1024, L.cols);
        roi.height = std::min(1024, L.rows);
        double strongest = -1;
        for (int y = stride; y + stride < L.rows; y += stride)
            for (int x = stride; x + stride < L.cols; x += stride) {
                double g = std::hypot(L.at<float>(y + stride, x) - L.at<float>(y - stride, x),
                                      L.at<float>(y, x + stride) - L.at<float>(y, x - stride));
                if (g > strongest) {
                    strongest = g;
                    roi.x = std::clamp(x - roi.width / 2, 0, L.cols - roi.width);
                    roi.y = std::clamp(y - roi.height / 2, 0, L.rows - roi.height);
                }
            }
    }
    cv::Mat tile = cv::Mat::zeros(roi.size(), CV_64F), temp;
    for (const auto &channel : image.planes) {
        channel(roi).convertTo(temp, CV_64F);
        tile += temp;
    }
    tile /= double(image.planes.size());
    const int w = tile.cols, h = tile.rows;
    int margin = std::min(std::max(8, int(std::nearbyint(4.5 * scale))), std::min(h, w) / 6),
        r = std::min(std::max(6, int(std::nearbyint(4.5 * scale))), margin);
    if (h < 2 * margin + 4 || w < 2 * margin + 4 || r < 4)
        return {};
    auto inner = tile(cv::Rect(margin, margin, w - margin * 2, h - margin * 2));
    Samples values;
    values.reserve(inner.total());
    for (int y = 0; y < inner.rows; ++y) {
        const double *row = inner.ptr<double>(y);
        values.insert(values.end(), row, row + inner.cols);
    }
    double bg = median(values);
    Samples dev(values.size());
    std::transform(values.begin(), values.end(), dev.begin(), [=](double x) { return std::abs(x - bg); });
    double noise = 1.4826 * percentile(std::move(dev), .5), peak = *std::max_element(values.begin(), values.end());
    if (peak <= bg)
        return {};
    if (noise <= 1.e-12) {
        double cut = percentile(values, .7);
        values.erase(std::remove_if(values.begin(), values.end(), [=](double x) { return x > cut; }),
                     values.end());
        noise = std::max(sd(values), 1.e-9);
    }
    cv::Mat sm;
    const cv::Mat taps(cv::Vec3d(.25, .5, .25), true);
    cv::sepFilter2D(tile, sm, -1, taps, taps, {-1, -1}, 0, cv::BORDER_REPLICATE);
    std::vector<std::pair<double, cv::Point>> peaks;
    double thr = bg + std::max(noise * 10, .0012 * (peak - bg));
    for (int y = margin; y < h - margin; y++)
        for (int x = margin; x < w - margin; x++) {
            double v = sm.at<double>(y, x);
            if (v <= thr)
                continue;
            bool maximum = true;
            int plateau = 0;
            for (int dy = -1; dy <= 1; dy++)
                for (int dx = -1; dx <= 1; dx++) {
                    double neighbor = sm.at<double>(y + dy, x + dx);
                    maximum &= v >= neighbor;
                    plateau += neighbor >= .995 * v;
                }
            if (maximum && plateau < 4)
                peaks.push_back({v, {x, y}});
        }
    size_t count = std::min<size_t>(400, peaks.size());
    std::partial_sort(peaks.begin(), peaks.begin() + count, peaks.end(),
                      [](auto &a, auto &b) { return a.first > b.first; });
    int local = std::min(margin, std::max(3, int(std::nearbyint(2.5 * scale)))), accepted = 0;
    std::vector<std::pair<double, double>> hits;
    for (size_t i = 0; i < count && accepted < 40; i++) {
        auto [level, pos] = peaks[i];
        cv::Rect box(pos.x - local, pos.y - local, 2 * local + 1, 2 * local + 1);
        double maxVal;
        cv::minMaxLoc(sm(box), nullptr, &maxVal);
        if (level < maxVal)
            continue;
        ++accepted;
        if (pos.x - r < 1 || pos.y - r < 1 || pos.x + r + 1 >= w || pos.y + r + 1 >= h)
            continue;
        cv::Mat patch = tile(cv::Rect(pos.x - r, pos.y - r, 2 * r + 1, 2 * r + 1));
        double top = patch.at<double>(r, r);
        if (cv::countNonZero(patch >= .995 * top) >= 4)
            continue;
        Samples annulus;
        for (int y = -r; y <= r; y++)
            for (int x = -r; x <= r; x++) {
                double d = std::hypot(x, y);
                if (d >= .70 * r && d <= .98 * r)
                    annulus.push_back(patch.at<double>(y + r, x + r));
            }
        double base = median(annulus), height = top - base;
        if (height < std::max(8 * noise, 1.e-6) ||
            *std::max_element(annulus.begin(), annulus.end()) - base > .25 * height ||
            percentile(annulus, .9) - base > .12 * height)
            continue;
        auto fit = fitPoint(patch, base);
        if (fit && fit->r2 >= .92 && std::abs(fit->x) <= 1.5 && std::abs(fit->y) <= 1.5 &&
            fit->minor >= .9 * scale && fit->major <= 5.5 * scale && fit->major / fit->minor <= 1.65 &&
            fit->amplitude >= 8 * noise) {
            hits.push_back({fit->amplitude, fit->width});
            detail = QStringLiteral("点源实测（x=%1, y=%2，%3×%4 px，R²=%5）")
                         .arg(pos.x + roi.x)
                         .arg(pos.y + roi.y)
                         .arg(fit->major, 0, 'f', 2)
                         .arg(fit->minor, 0, 'f', 2)
                         .arg(fit->r2, 0, 'f', 4);
        }
    }
    if (hits.empty())
        return {};
    std::sort(hits.rbegin(), hits.rend());
    Samples widths;
    for (auto [amp, width] : hits)
        if (amp >= .35 * hits.front().first && widths.size() < 5)
            widths.push_back(width);
    const double width = median(widths);
    if (hits.size() > 1)
        detail =
            QStringLiteral("点源实测（%1 颗星/卫星，中值 %2 px）").arg(widths.size()).arg(width, 0, 'f', 2);
    return width;
}
} // namespace

void measurePsf(Image &image, const Settings &settings) {
    const double scale = settings.scale;
    double kernelSigma = scale * settings.kernelWidth;
    if (settings.kernel == "square")
        kernelSigma /= std::sqrt(12.);
    const double floor = sigmaToFwhm * std::hypot(scale / std::sqrt(12.), kernelSigma);
    image.fwhm = floor;
    image.fwhmMethod = QStringLiteral("theoretical");
    const QString floorText = QStringLiteral("像元响应与投影核的高斯等效下限 %1 px").arg(floor, 0, 'f', 2);
    image.fwhmDetail = floorText + QStringLiteral("，未取得有效的点源或外缘拟合");
    if (image.planes.empty())
        return;
    const size_t c = image.planes.size() == 3 ? 1 : 0;
    for (int i = 0; i < 2; i++) {
        bool useEdge = (settings.mode == Mode::Lunar) == (i == 0);
        QString detail;
        auto width = useEdge ? limb(image.planes[c], image.weights.empty() ? cv::Mat() : image.weights[c],
                                    scale, detail)
                             : pointSource(image, scale, detail);
        if (width && *width >= floor) {
            image.fwhm = *width;
            image.fwhmDetail = detail + QStringLiteral(" · ") + floorText;
            image.fwhmMethod = useEdge ? QStringLiteral("edge_esf") : QStringLiteral("point_source");
            return;
        }
        if (width)
            image.fwhmDetail =
                floorText + QStringLiteral("，拟合值 %1 px 低于下限 · ").arg(*width, 0, 'f', 2) + detail;
    }
}
std::vector<WeightStats> weightStats(const Image &image) {
    std::vector<WeightStats> out;
    for (const cv::Mat &plane : image.weights) {
        int mx = std::min(std::max(4, plane.cols / 8), (plane.cols - 1) / 2);
        int my = std::min(std::max(4, plane.rows / 8), (plane.rows - 1) / 2);
        auto inner = plane(cv::Rect(mx, my, plane.cols - 2 * mx, plane.rows - 2 * my));
        cv::Scalar mean, sigma;
        cv::meanStdDev(inner, mean, sigma);
        double low;
        cv::minMaxLoc(inner, &low);
        size_t empty = 0;
        if (low <= 1.e-12f)
            for (int y = 0; y < inner.rows; y++) {
                const float *row = inner.ptr<float>(y);
                empty += std::count_if(row, row + inner.cols, [](float x) { return x <= 1.e-12f; });
            }
        out.push_back({low, mean[0], sigma[0] / std::max(mean[0], 1.e-9), empty});
    }
    return out;
}
} // namespace astro
