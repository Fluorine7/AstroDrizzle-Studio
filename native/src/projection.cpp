#include "splat.hpp"
#include "math.hpp"
#include <atomic>
#include <chrono>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace astro {
namespace {

double axisWeight(double delta, double width, bool gaussian) {
    if (gaussian) {
        if (std::abs(delta) > 2.5 * width)
            return 0;
        return std::exp((-delta * delta) * (.5 / (width * width)));
    }
    double half = .5 * width;
    return std::max(0., std::min(half, delta + .5) - std::max(-half, delta - .5));
}

struct Tap {
    int source, target;
    float weight;
};
struct Axis {
    std::vector<Tap> taps;
    std::vector<double> common;
    int first, last;
};
struct Pixel {
    double x, y, weightedValue, weight;
    int ix, iy;
};
struct ScanRun {
    int begin, end;
};
// First moments in output pixel units, with exactly the same support,
// AP taper and per-frame weights as the channel being projected.
struct Moments {
    cv::Mat &x, &y;
};
using ChannelMoments = std::array<Moments *, 3>;

// Local to a worker range. Reuse allocations across frames and Bayer sites, never
// across concurrent jobs or reconstructions.
struct SplatScratch {
    Axis x, y;
    std::vector<float> tmpNum, tmpDen, tmpMoment, weighted;
    std::vector<Pixel> pixels;
    std::vector<ScanRun> runs;
    std::vector<double> horizontal;
};

bool regular(const std::vector<double> &coords) {
    if (coords.size() < 2)
        return false;
    const double pitch = coords[1] - coords[0];
    int integer = int(std::nearbyint(pitch));
    if (integer < 1 || std::abs(integer - pitch) >= 1e-9)
        return false;
    for (size_t i = 2; i < coords.size(); ++i)
        if (std::abs(coords[i] - coords[i - 1] - pitch) > 1e-9)
            return false;
    return true;
}

void footprints(Axis &axis, const std::vector<double> &coords, int dimension, double width, bool gaussian,
                bool lattice, double frameWeight) {
    const int radius = int(std::ceil(width * (gaussian ? 2.5 : .5) + .5));
    axis.taps.clear();
    axis.first = dimension;
    axis.last = -1;
    axis.taps.reserve(coords.size() * (2 * radius + 1));
    const double latticeStart = std::floor(coords.front() + .5);
    const double pitch = lattice ? std::nearbyint(coords[1] - coords[0]) : 0.;
    if (lattice) {
        axis.common.resize(2 * radius + 1);
        for (int tap = -radius; tap <= radius; ++tap)
            axis.common[tap + radius] = axisWeight(latticeStart + tap - coords.front(), width, gaussian);
    }
    // For a given target, tap = target - rounded center. Visiting centers in
    // descending order exactly reproduces the former ascending-tap sums. Keep
    // the original source order for ties (e.g. a slightly compressed channel).
    const auto rounded = [&](int i) {
        return lattice ? latticeStart + pitch * i : std::floor(coords[i] + .5);
    };
    auto add = [&](int i) {
        const double center = rounded(i);
        for (int tap = -radius; tap <= radius; ++tap) {
            const double position = center + tap;
            if (!(position >= 0 && position < dimension))
                continue;
            const int pixel = int(position);
            double weight =
                lattice ? axis.common[tap + radius] : axisWeight(pixel - coords[i], width, gaussian);
            if (weight <= 0)
                continue;
            axis.taps.push_back({i, pixel, float(weight * frameWeight)});
            axis.first = std::min(axis.first, pixel);
            axis.last = std::max(axis.last, pixel);
        }
    };
    if (lattice || std::is_sorted(coords.begin(), coords.end())) {
        for (int end = int(coords.size()); end > 0;) {
            int begin = end - 1;
            while (!lattice && begin > 0 && rounded(begin - 1) == rounded(end - 1))
                --begin;
            for (int i = begin; i < end; ++i)
                add(i);
            end = begin;
        }
    } else {
        std::vector<int> order(coords.size());
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int i, int j) { return rounded(i) > rounded(j); });
        for (int i : order)
            add(i);
    }
}

bool separable(cv::Mat &num, cv::Mat &den, const cv::Mat &values, const cv::Mat &weights,
               const std::vector<double> &xs, const std::vector<double> &ys, bool gaussian, double width,
               double fw, SplatScratch &scratch, Moments *moments) {
    bool lattice = regular(xs) && regular(ys);
    auto &x = scratch.x, &y = scratch.y;
    auto &tmpNum = scratch.tmpNum, &tmpDen = scratch.tmpDen, &weighted = scratch.weighted;
    footprints(x, xs, num.cols, width, gaussian, lattice, 1);
    footprints(y, ys, num.rows, width, gaussian, lattice, fw);
    if (x.taps.empty() || y.taps.empty())
        return false;
    const int span = x.last - x.first + 1;
    tmpNum.resize(span);
    tmpDen.resize(span);
    if (moments)
        scratch.tmpMoment.resize(span);
    weighted.resize(weights.empty() ? 0 : values.cols);
    for (auto &tap : x.taps)
        tap.target -= x.first;
    // All vertical taps for one source row are adjacent. Consume the horizontal
    // projection immediately, keeping only one span of each intermediate plane.
    for (size_t j = 0; j < y.taps.size();) {
        const int row = y.taps[j].source;
        auto *val = values.ptr<float>(row);
        auto *win = weights.empty() ? nullptr : weights.ptr<float>(row);
        if (win) {
            for (int i = 0; i < values.cols; ++i)
                weighted[i] = val[i] * win[i];
            val = weighted.data();
        }
        float *tn = tmpNum.data(), *td = tmpDen.data();
        std::fill_n(tn, span, 0.f);
        std::fill_n(td, span, 0.f);
        auto *tm = scratch.tmpMoment.data();
        if (moments)
            std::fill_n(tm, span, 0.f);
        for (auto tap : x.taps) {
            const float ap = win ? win[tap.source] : 1.f;
            tn[tap.target] += val[tap.source] * tap.weight;
            td[tap.target] += ap * tap.weight;
            if (moments)
                tm[tap.target] += ap * tap.weight * float(xs[tap.source] - (x.first + tap.target));
        }
        do {
            const auto tap = y.taps[j++];
            float *n = num.ptr<float>(tap.target) + x.first, *d = den.ptr<float>(tap.target) + x.first;
            for (int i = 0; i < span; ++i) {
                n[i] += tn[i] * tap.weight;
                d[i] += td[i] * tap.weight;
            }
            if (moments) {
                auto *mx = moments->x.ptr<float>(tap.target) + x.first;
                auto *my = moments->y.ptr<float>(tap.target) + x.first;
                const float dy = float(ys[row] - tap.target);
                for (int i = 0; i < span; ++i) {
                    mx[i] += tm[i] * tap.weight;
                    my[i] += td[i] * tap.weight * dy;
                }
            }
        } while (j < y.taps.size() && y.taps[j].source == row);
    }
    return true;
}

// Integrate the four oriented drop edges clipped to the footprint of a unit output pixel.
double rotatedArea(double dx, double dy, double c, double s, double half) {
    if (std::min(std::abs(c), std::abs(s)) <= 1e-14) {
        return axisWeight(dx, 2 * half, false) * axisWeight(dy, 2 * half, false);
    }
    const double extent = half * (std::abs(c) + std::abs(s));
    const double pixel = .5 * (std::abs(c) + std::abs(s));
    const double u = std::abs(c * dx + s * dy), v = std::abs(-s * dx + c * dy);
    const double x = std::abs(dx), y = std::abs(dy);
    if (x >= extent + .5 || y >= extent + .5 || u >= half + pixel || v >= half + pixel)
        return 0;
    if (u + pixel <= half && v + pixel <= half)
        return 1;
    const double area = 4 * half * half;
    if (x + extent <= .5 && y + extent <= .5)
        return area;
    double x0 = half * (s - c), y0 = -half * (s + c);
    double ex = 2 * half * c, ey = 2 * half * s, integral = 0;
    for (int side = 0; side < 4; ++side) {
        if (ex != 0) {
            double a = std::clamp((dx - .5 - x0) / ex, 0., 1.);
            double b = std::clamp((dx + .5 - x0) / ex, 0., 1.);
            if (a > b)
                std::swap(a, b);
            double low = y0 + ey * a - (dy - .5), high = y0 + ey * b - (dy - .5);
            if (low > high)
                std::swap(low, high);
            double lo = std::clamp(low, 0., 1.), hi = std::clamp(high, 0., 1.);
            double ramp = .5 * (hi + lo) * (hi - lo);
            double plateau = std::max(high - std::max(low, 1.), 0.);
            double height = high > low ? (ramp + plateau) / (high - low) : lo;
            integral -= ex * (b - a) * height;
        }
        x0 += ex;
        y0 += ey;
        double nextX = -ey;
        ey = ex;
        ex = nextX;
    }
    return std::clamp(integral, 0., std::min(1., area));
}

// The original loops visited offsets (dy, dx) in ascending order, then source pixels.
// At a fixed destination that is exactly descending (iy, ix), stable for ties.
// Sort short lists of scanline runs instead of all samples for ordinary field rotation.
template <typename Visit> void visitGaussianBatch(SplatScratch &scratch, Visit visit) {
    auto &pixels = scratch.pixels;
    auto &runs = scratch.runs;
    runs.clear();
    for (int begin = 0, n = int(pixels.size()); begin < n;) {
        int end = begin + 1;
        while (end < n && pixels[end].iy == pixels[begin].iy && pixels[end].ix > pixels[end - 1].ix)
            ++end;
        runs.push_back({begin, end});
        begin = end;
    }
    auto earlier = [](const Pixel &a, const Pixel &b) {
        return a.iy != b.iy ? a.iy > b.iy : a.ix > b.ix;
    };
    std::sort(runs.begin(), runs.end(), [&](ScanRun a, ScanRun b) {
        return earlier(pixels[a.begin], pixels[b.begin]);
    });
    for (size_t i = 1; i < runs.size(); ++i) {
        if (!earlier(pixels[runs[i - 1].begin], pixels[runs[i].end - 1])) {
            // Interleaved runs or repeated centres require preserving input order for ties.
            std::stable_sort(pixels.begin(), pixels.end(), earlier);
            for (const auto &p : pixels)
                visit(p);
            return;
        }
    }
    for (auto run : runs)
        for (int j = run.end; j > run.begin;)
            visit(pixels[--j]);
}

// Evaluate exp(-t) over the bounded Gaussian support. Tabulate at
// 1/512 intervals; the fourth-order remainder is < 2.4e-16 for t <= 3.125.
// Compute in double before adding to the original float accumulators.
double gaussianTap(double delta, double invVariance) {
    static const auto table = [] {
        std::array<double, 1601> a{};
        for (size_t i = 0; i < a.size(); ++i)
            a[i] = std::exp(-double(i) / 512.);
        return a;
    }();
    const double t = delta * delta * invVariance;
    const int i = int(t * 512);
    const double r = i * (1. / 512) - t;
    return table[i] * (1. + r * (1. + r * (.5 + r * (1. / 6 + r * (1. / 24)))));
}

bool gaussianBatch(cv::Mat &num, cv::Mat &den, double width, int radius, SplatScratch &scratch,
                   Moments *moments) {
    auto &wx = scratch.horizontal;
    wx.resize(std::min(num.cols, 2 * radius + 1));
    const double extent = 2.5 * width;
    bool used = false;
    const double invVariance = .5 / (width * width);
    visitGaussianBatch(scratch, [&](const Pixel &p) {
        int left = std::max(0, p.ix - radius), right = std::min(num.cols - 1, p.ix + radius);
        while (left <= right && p.x - left > extent)
            ++left;
        while (right >= left && right - p.x > extent)
            --right;
        if (left > right)
            return;
        for (int x = left; x <= right; ++x)
            wx[x - left] = gaussianTap(x - p.x, invVariance);
        const int last = std::min(num.rows - 1, p.iy + radius);
        for (int y = std::max(0, p.iy - radius); y <= last; ++y) {
            if (std::abs(y - p.y) > extent)
                continue;
            const double wy = gaussianTap(y - p.y, invVariance);
            auto *n = num.ptr<float>(y);
            auto *d = den.ptr<float>(y);
            auto *mx = moments ? moments->x.ptr<float>(y) : nullptr;
            auto *my = moments ? moments->y.ptr<float>(y) : nullptr;
            for (int x = left; x <= right; ++x) {
                const double weight = wx[x - left] * wy;
                n[x] = float(n[x] + weight * p.weightedValue);
                d[x] = float(d[x] + weight * p.weight);
                if (moments) {
                    const double w = weight * p.weight;
                    mx[x] += float(w * (p.x - x));
                    my[x] += float(w * (p.y - y));
                }
            }
            used = true;
        }
    });
    return used;
}

bool rotatedSplat(cv::Mat &num, cv::Mat &den, const cv::Mat &values, const cv::Mat &weights,
                  const std::vector<double> &xs, const std::vector<double> &ys, double c, double s,
                  bool gaussian, double width, double fw, SplatScratch &scratch, Moments *moments) {
    const double extent = gaussian ? 2.5 * width : .5 * width * (std::abs(c) + std::abs(s)) + .5;
    const int radius = int(std::ceil(extent));
    const int batchRows = std::max(1, 65536 / values.cols);
    bool used = false;
    auto &pixels = scratch.pixels;
    for (int start = 0; start < values.rows; start += batchRows) {
        pixels.clear();
        for (int i = start; i < std::min(values.rows, start + batchRows); ++i) {
            const auto *val = values.ptr<double>(i);
            const auto *win = weights.empty() ? nullptr : weights.ptr<float>(i);
            for (int j = 0; j < values.cols; ++j) {
                double x = c * xs[j] - s * ys[i] + .5 * num.cols;
                double y = s * xs[j] + c * ys[i] + .5 * num.rows;
                if (x < -extent || x > num.cols - 1 + extent || y < -extent || y > num.rows - 1 + extent)
                    continue;
                double weight = win ? double(win[j] * float(fw)) : fw;
                if (weight <= 0)
                    continue;
                pixels.push_back(
                    {x, y, val[j] * weight, weight, int(std::floor(x + .5)), int(std::floor(y + .5))});
            }
        }
        if (gaussian) {
            used |= gaussianBatch(num, den, width, radius, scratch, moments);
            continue;
        }
        for (int dy = -radius; dy <= radius; ++dy) {
            for (int dx = -radius; dx <= radius; ++dx) {
                for (const auto &p : pixels) {
                    int tx = p.ix + dx, ty = p.iy + dy;
                    if (tx < 0 || tx >= num.cols || ty < 0 || ty >= num.rows)
                        continue;
                    double ddx = tx - p.x, ddy = ty - p.y;
                    double weight = rotatedArea(ddx, ddy, c, s, .5 * width);
                    if (weight <= 0)
                        continue;
                    auto &n = num.at<float>(ty, tx);
                    auto &d = den.at<float>(ty, tx);
                    n = float(n + weight * p.weightedValue);
                    d = float(d + weight * p.weight);
                    used = true;
                }
            }
        }
    }
    return used;
}

bool splatImpl(cv::Mat &num, cv::Mat &den, const cv::Mat &values, const cv::Mat &weights,
               const std::vector<double> &xs, const std::vector<double> &ys, bool rotated, double cosine,
               double sine, const std::string &kernel, double param, double step, double frameWeight,
               SplatScratch &scratch, Moments *moments = nullptr) {
    if (values.empty())
        return false;
    if (kernel != "gaussian" && kernel != "square")
        throw std::invalid_argument("Unsupported Drizzle kernel");
    const double width = param * step;
    if (!(param > 0 && step > 0 && width >= 1.e-100) || !std::isfinite(width) ||
        width > std::numeric_limits<int>::max() / 8.)
        throw std::invalid_argument("Invalid Drizzle footprint");
    if (values.cols != int(xs.size()) || values.rows != int(ys.size()) ||
        values.type() != (rotated ? CV_64F : CV_32F) ||
        (!weights.empty() && (weights.size() != values.size() || weights.type() != CV_32F)))
        throw std::invalid_argument("Invalid splat plane");
    bool gauss = kernel == "gaussian";
    return rotated ? rotatedSplat(num, den, values, weights, xs, ys, cosine, sine, gauss, width,
                                  frameWeight, scratch, moments)
                   : separable(num, den, values, weights, xs, ys, gauss, width, frameWeight, scratch, moments);
}

struct PlaneSite {
    int channel;
    cv::Point xy;
    cv::Mat window;
};

std::vector<PlaneSite> windowSites(int side, bool bayer, int channels, const std::string &pattern) {
    std::vector<double> taper(side);
    for (int i = 0; i < side; ++i) {
        double s = std::sin(pi * (i + .5) / side);
        taper[i] = s * s;
    }
    const auto cfa = bayer ? sites(pattern) : std::array<cv::Point, 4>{};
    int stride = bayer ? 2 : 1;
    std::vector<PlaneSite> output;
    for (int i = 0; i < (bayer ? 4 : channels); ++i) {
        cv::Point xy = bayer ? cfa[i] : cv::Point{};
        cv::Mat window((side - xy.y + stride - 1) / stride, (side - xy.x + stride - 1) / stride, CV_32F);
        for (int y = 0; y < window.rows; ++y)
            for (int x = 0; x < window.cols; ++x) {
                window.at<float>(y, x) =
                    float(std::max(.02, taper[xy.y + stride * y] * taper[xy.x + stride * x]));
            }
        int ch = bayer ? std::array<int, 4>{0, 1, 1, 2}[i] : i;
        output.push_back({ch, xy, window});
    }
    return output;
}

double projectAxis(double raw, double offset, double center, double scale, double translation, double step) {
    return (offset + (raw - center)) * scale - (translation * step + (scale - step) * raw);
}

void centers(std::vector<double> &result, int start, int count, int stride, double offset, double center,
             double scale, double translation, double chromaticScale, double outCenter) {
    result.resize(count);
    for (int i = 0; i < count; ++i) {
        const double raw = start + stride * i;
        result[i] = projectAxis(raw, offset, center, scale, translation, chromaticScale) + outCenter;
    }
}

template <class T>
void extractSite(cv::Mat &plane, const cv::Mat &source, const PlaneSite &site, cv::Size size, int stride,
                 double alpha) {
    plane.create(size, cv::traits::Depth<T>::value);
    const int channels = source.channels();
    const int channel = channels == 3 ? site.channel : 0;
    const float norm = float(1. / alpha);
    // Read only this site's samples. Convert before normalizing, just as the
    // whole-window convertTo did, including float rounding for scaled FITS.
    auto gather = [&](const cv::Mat &raw, auto sample) {
        using Pixel = decltype(sample);
        for (int y = 0; y < plane.rows; ++y) {
            const Pixel *src = raw.ptr<Pixel>(y * stride + site.xy.y) + site.xy.x * channels + channel;
            T *dst = plane.ptr<T>(y);
            for (int x = 0; x < plane.cols; ++x) {
                const T value = static_cast<T>(src[x * stride * channels]);
                if constexpr (std::is_same_v<T, float>)
                    dst[x] = value * norm;
                else
                    dst[x] = value / alpha;
            }
        }
    };
    switch (source.depth()) {
    case CV_8U:
        return gather(source, uint8_t{});
    case CV_16U:
        return gather(source, uint16_t{});
    case CV_16S:
        return gather(source, int16_t{});
    case CV_32S:
        return gather(source, int32_t{});
    case CV_32F:
        return gather(source, float{});
    case CV_64F:
        return gather(source, double{});
    default:
        cv::Mat converted;
        source.convertTo(converted, plane.depth());
        gather(converted, T{});
    }
}

struct WindowScratch {
    cv::Mat values;
    std::vector<double> xs, ys;
    SplatScratch splat;
};

bool projectWindow(Image &out, const Frame &frame, const Patch &patch, const Window &window,
                   const Sampling &plan, const Settings &settings, const std::vector<PlaneSite> &sites,
                   bool rotated, int stride, double alpha, int channel, WindowScratch &scratch,
                   const ChannelMoments &moments) {
    const int k = window.frame;
    const cv::Rect sensorRect(0, 0, frame.raw.cols, frame.raw.rows);
    const cv::Rect observed = cv::Rect(window.origin, cv::Size(plan.side, plan.side)) & sensorRect;
    if (observed.empty())
        return false;
    auto &[values, xs, ys, buffers] = scratch;
    const cv::Mat source = frame.raw(observed);
    const double angle = rotated ? plan.angles[k] * (pi / 180) : 0;
    bool hit = false;
    for (const auto &site : sites) {
        int c = site.channel;
        if (channel >= 0 && c != channel)
            continue;
        int width = (observed.width + stride - 1 - site.xy.x) / stride;
        int height = (observed.height + stride - 1 - site.xy.y) / stride;
        if (!width || !height)
            continue;
        const cv::Point local = observed.tl() - window.origin;
        const cv::Rect region(local.x / stride, local.y / stride, width, height);
        cv::Mat weights = site.window(region);
        if (rotated)
            extractSite<double>(values, source, site, region.size(), stride, alpha);
        else
            extractSite<float>(values, source, site, region.size(), stride, alpha);
        const double step = settings.scale / plan.colorScale[c];
        Point shift = plan.colorOffset[c][k];
        centers(xs, observed.x + site.xy.x, width, stride, patch.offset.x, window.center.x, settings.scale,
                shift.x, step, rotated ? 0 : .5 * out.planes[c].cols);
        centers(ys, observed.y + site.xy.y, height, stride, patch.offset.y, window.center.y, settings.scale,
                shift.y, step, rotated ? 0 : .5 * out.planes[c].rows);
        hit |=
            splatImpl(out.planes[c], out.weights[c], values, weights, xs, ys, rotated, std::cos(angle),
                      std::sin(angle), settings.kernel, settings.kernelWidth, step, window.weight, buffers,
                      moments[c]);
    }
    return hit;
}

// Dividing by the coverage recovers a constant field, but a ramp is evaluated
// at the weighted sample centroid. Transport it back to the output pixel center
// using the slope of this channel only. Opposite taps are one CFA period apart.
// For half-integer scales average the two stencils centered at +/- 0.5 pixels.
void recenter(cv::Mat &num, const cv::Mat &den, Moments &moments, double scale,
              int percent, const Progress &progress) {
    const int period = int(std::round(2 * scale));
    const int h = (period + 1) / 2;
    const bool half = period % 2 != 0;
    const float slope = (half ? .5f : 1.f) / period;
    for (int start = 0; start < num.rows; start += 256) {
        report(progress, percent, QStringLiteral("校正 Bayer 采样中心"));
        cv::parallel_for_(cv::Range(start, std::min(start + 256, num.rows)), [&](const cv::Range &rows) {
            for (int y = rows.start; y < rows.end; ++y) {
                const float *n = num.ptr<float>(y), *d = den.ptr<float>(y);
                float *dst = moments.x.ptr<float>(y);
                const float *my = moments.y.ptr<float>(y);
                if (y < h || y >= num.rows - h) {
                    std::copy_n(n, num.cols, dst);
                    continue;
                }
                const float *up = num.ptr<float>(y - h), *down = num.ptr<float>(y + h);
                const float *du = den.ptr<float>(y - h), *dd = den.ptr<float>(y + h);
                const float *up2 = num.ptr<float>(y - h + 1), *down2 = num.ptr<float>(y + h - 1);
                const float *du2 = den.ptr<float>(y - h + 1), *dd2 = den.ptr<float>(y + h - 1);
                for (int x = 0; x < num.cols; ++x) {
                    const float mx = dst[x], w = d[x];
                    dst[x] = n[x];
                    if (x < h || x >= num.cols - h || w <= 1e-12f)
                        continue;
                    const float minWeight = std::max(1e-12f, .05f * w);
                    if (d[x - h] <= minWeight || d[x + h] <= minWeight ||
                        du[x] <= minWeight || dd[x] <= minWeight)
                        continue;
                    const float left = n[x - h] / d[x - h], right = n[x + h] / d[x + h];
                    const float top = up[x] / du[x], bottom = down[x] / dd[x];
                    float dx = right - left, dy = bottom - top;
                    if (half) {
                        if (d[x - h + 1] <= minWeight || d[x + h - 1] <= minWeight ||
                            du2[x] <= minWeight || dd2[x] <= minWeight)
                            continue;
                        dx += n[x + h - 1] / d[x + h - 1] - n[x - h + 1] / d[x - h + 1];
                        dy += down2[x] / dd2[x] - up2[x] / du2[x];
                    }
                    // Limit extrapolation with sparse coverage, and avoid creating
                    // extrema at the limb. Keep the original denominator intact.
                    const float limit = .25f * period * w;
                    const float shift = std::clamp(mx, -limit, limit) * dx +
                                        std::clamp(my[x], -limit, limit) * dy;
                    const float lo = std::min(std::min(left, right), std::min(top, bottom));
                    const float hi = std::max(std::max(left, right), std::max(top, bottom));
                    dst[x] = std::clamp(n[x] - slope * shift, std::min(n[x], w * lo),
                                       std::max(n[x], w * hi));
                }
            }
        });
    }
    std::swap(num, moments.x);
}

// The transformed input square and kernel support bound every pixel a patch can write,
// including the zero-filled gaps between taps in the separable kernel.
cv::Rect patchBounds(const Patch &patch, const Sampling &plan, const Settings &s, cv::Size output,
                     int channels, bool rotated) {
    double left = output.width, right = -1, top = output.height, bottom = -1;
    const double half = (plan.side - 1) * .5;
    for (const auto &w : patch.windows) {
        const double angle = rotated ? plan.angles[w.frame] * (pi / 180) : 0;
        const double cs = std::cos(angle), sn = std::sin(angle);
        const double extent = std::abs(cs) + std::abs(sn);
        for (int c = 0; c < channels; ++c) {
            const double step = s.scale / plan.colorScale[c];
            const auto shift = plan.colorOffset[c][w.frame];
            const double x = projectAxis(w.origin.x + half, patch.offset.x, w.center.x, s.scale, shift.x, step);
            const double y = projectAxis(w.origin.y + half, patch.offset.y, w.center.y, s.scale, shift.y, step);
            const double cx = cs * x - sn * y + .5 * output.width;
            const double cy = sn * x + cs * y + .5 * output.height;
            const double drop = s.kernelWidth * step * (s.kernel == "gaussian" ? 2.5 : .5 * extent);
            const double radius = half * step * extent + drop + 2; // pixel edge and rounding margin
            left = std::min(left, cx - radius);
            right = std::max(right, cx + radius);
            top = std::min(top, cy - radius);
            bottom = std::max(bottom, cy + radius);
        }
    }
    if (right < left || bottom < top)
        return {};
    const auto clip = [](double edge, int limit) { return int(std::clamp(edge, 0., double(limit))); };
    return {cv::Point(clip(left, output.width), clip(top, output.height)),
            cv::Point(clip(std::ceil(right + 1), output.width), clip(std::ceil(bottom + 1), output.height))};
}

// A cell records the earliest pass in which it is free. Overlapping patches therefore
// accumulate in input order; patches in the same pass own disjoint output pixels.
std::vector<std::vector<int>> projectionPasses(const Sampling &plan, const Settings &s, cv::Size size,
                                                int channels, bool rotated, const Progress &progress) {
    std::vector<std::vector<int>> passes;
    if (cv::getNumThreads() == 1) {
        for (int i = 0; i < int(plan.patches.size()); ++i)
            passes.push_back({i});
        return passes;
    }
    const int cell = std::max(16, int(plan.side * s.scale / 8));
    cv::Mat1i available(1 + (size.height - 1) / cell, 1 + (size.width - 1) / cell, 0);
    for (int i = 0; i < int(plan.patches.size()); ++i) {
        if (i % 128 == 0)
            report(progress, 0, QStringLiteral("安排月面 AP 投影"));
        const cv::Rect area = patchBounds(plan.patches[i], plan, s, size, channels, rotated);
        if (area.empty())
            continue;
        const cv::Point first(area.x / cell, area.y / cell);
        const cv::Point end(1 + (area.br().x - 1) / cell, 1 + (area.br().y - 1) / cell);
        cv::Mat cells = available(cv::Rect(first, end));
        double next = 0;
        cv::minMaxLoc(cells, nullptr, &next);
        const int pass = int(next);
        if (pass == int(passes.size()))
            passes.emplace_back();
        passes[pass].push_back(i);
        cells.setTo(pass + 1);
    }
    return passes;
}
} // namespace

bool splat(cv::Mat &num, cv::Mat &den, const cv::Mat &values, const cv::Mat &weights,
           const std::vector<double> &xs, const std::vector<double> &ys, bool rotated, double cosine,
           double sine, const std::string &kernel, double param, double step, double frameWeight) {
    SplatScratch scratch;
    return splatImpl(num, den, values, weights, xs, ys, rotated, cosine, sine, kernel, param, step,
                     frameWeight, scratch);
}

Image projectLunar(const Sequence &seq, const Alignment &alignment, const Sampling &plan,
                   const Settings &settings, const Progress &progress) {
    if (seq.frames.empty() || plan.patches.empty() || plan.side <= 0 ||
        plan.angles.size() != seq.frames.size())
        throw std::invalid_argument("无有效月面采样方案");
    if (!(settings.scale >= 1. && settings.scale <= 4.))
        throw std::invalid_argument("无效的月面重建倍率");
    const cv::Mat &raw = seq.frames.front().raw;
    const bool bayer = !settings.pattern.empty() && raw.channels() == 1;
    const int channels = bayer ? 3 : raw.channels();
    if (channels != 1 && channels != 3)
        throw std::invalid_argument("不支持的通道数量");
    cv::Size size = settings.outputSize;
    if (size == cv::Size{})
        size = automaticOutputSize(raw.size(), settings.scale);
    if (size.empty())
        throw std::invalid_argument("输出画幅为空");
    // Guard the full numerator/weight store before allocating any of its planes.
    if (size_t(size.height) >
        size_t(std::numeric_limits<ptrdiff_t>::max()) / (2 * channels * sizeof(float)) / size_t(size.width))
        throw std::length_error("输出画幅所需内存超出地址范围");
    report(progress, 0, QStringLiteral("准备月面重建画幅与覆盖权重"));
    auto siteWindows = windowSites(plan.side, bayer, channels, settings.pattern);
    Image out;
    for (int c = 0; c < channels; ++c) {
        out.planes.push_back(cv::Mat::zeros(size, CV_32F));
        out.weights.push_back(cv::Mat::zeros(size, CV_32F));
    }
    bool rotated =
        std::any_of(plan.angles.begin(), plan.angles.end(), [](double a) { return std::abs(a) > 1e-4; });
    std::vector<bool> used(seq.frames.size());
    int lastPercent = -1;
    auto lastReport = std::chrono::steady_clock::now();
    const auto passes = projectionPasses(plan, settings, size, channels, rotated, progress);
    size_t total = 0, done = 0;
    for (const auto &pass : passes)
        for (int m : pass)
            total += plan.patches[m].windows.size();
    // Bound scratch storage per active worker and return regularly to the caller for cancellation.
    const auto pixels = size_t(plan.side) * plan.side;
    const int workers = int(std::clamp<size_t>((128u << 20) / std::max<size_t>(1, 96 * pixels), 1, 12));
    const size_t chunk = std::clamp<size_t>(1000000 / pixels, 1, 128);
    auto accumulate = [&](int onlyChannel, const ChannelMoments &moments, size_t cost) {
        for (const auto &pass : passes) {
            // A narrow pass may have fewer independent patches than cores. Split by
            // output plane, keeping both green sites and all frames in their original order.
            const bool split = onlyChannel < 0 && int(pass.size()) < std::min(workers, cv::getNumThreads());
            const int planes = split ? channels : 1;
            const int jobs = int(pass.size()) * planes;
            std::vector<std::vector<int>> hits(jobs);
            size_t longest = 0;
            for (int m : pass)
                longest = std::max(longest, plan.patches[m].windows.size());
            for (size_t start = 0; start < longest; start += chunk) {
                cv::parallel_for_(
                    cv::Range(0, jobs),
                    [&](const cv::Range &range) {
                        WindowScratch scratch;
                        for (int i = range.start; i < range.end; ++i) {
                            const auto &patch = plan.patches[pass[i / planes]];
                            const int channel = split ? i % planes : onlyChannel;
                            for (size_t j = start; j < std::min(start + chunk, patch.windows.size()); ++j) {
                                const auto &window = patch.windows[j];
                                const int k = window.frame;
                                const double alpha =
                                    settings.normalize ? std::max(1e-3, alignment.alphas.at(k)) : 1.;
                                if (projectWindow(out, seq.frames.at(k), patch, window, plan, settings,
                                                  siteWindows, rotated, bayer ? 2 : 1, alpha, channel, scratch,
                                                  moments))
                                    hits[i].push_back(k);
                            }
                        }
                    },
                    std::min(workers, jobs));
                for (auto &frames : hits) {
                    for (int k : frames)
                        used[k] = true;
                    frames.clear();
                }
                for (int m : pass) {
                    const size_t n = plan.patches[m].windows.size();
                    if (n > start)
                        done += cost * std::min(chunk, n - start);
                }
                const int percent = int(96. * done / total);
                const auto now = std::chrono::steady_clock::now();
                if (progress && (percent != lastPercent || now - lastReport > std::chrono::milliseconds(200))) {
                    report(progress, percent, QStringLiteral("月面 AP 重建 %1%").arg(percent));
                    lastPercent = percent;
                    lastReport = now;
                }
            }
        }
    };
    if (bayer && settings.recenterBayer && settings.kernel == "gaussian") {
        // Small crops often have only one independent AP per pass. Keep
        // plane parallelism when four extra float arrays fit within 32 MiB.
        if (out.planes.front().total() <= (2u << 20) && cv::getNumThreads() > 1) {
            cv::Mat1f rx(size, 0.f), ry(size, 0.f), bx(size, 0.f), by(size, 0.f);
            Moments red{rx, ry}, blue{bx, by};
            accumulate(-1, {&red, nullptr, &blue}, 1);
            recenter(out.planes[0], out.weights[0], red, settings.scale, 96, progress);
            recenter(out.planes[2], out.weights[2], blue, settings.scale, 96, progress);
        } else {
            // On large frames reuse the not-yet-projected green planes.
            total *= 4;
            Moments pair{out.planes[1], out.weights[1]};
            for (int c : {0, 2}) {
                ChannelMoments moments{};
                moments[c] = &pair;
                accumulate(c, moments, 1);
                recenter(out.planes[c], out.weights[c], pair, settings.scale, c == 0 ? 24 : 48, progress);
                pair.x.setTo(0);
                pair.y.setTo(0);
            }
            accumulate(1, {}, 2);
        }
        out.bayerRecentered = true;
    } else {
        accumulate(-1, {}, 1);
    }
    const float adu = float(std::max(seq.rawMax, 1e-6));
    std::atomic<bool> covered{false};
    for (int c = 0; c < channels; ++c) {
        for (int start = 0; start < size.height; start += 512) {
            report(progress, 96 + int(3. * (c + double(start) / size.height) / channels),
                   QStringLiteral("归一化线性重建图像"));
            const cv::Range rows(start, std::min(start + 512, size.height));
            auto normalize = [&](const cv::Range &range) {
                bool hit = false;
                for (int y = range.start; y < range.end; ++y) {
                    float *n = out.planes[c].ptr<float>(y);
                    const float *d = out.weights[c].ptr<float>(y);
                    for (int x = 0; x < size.width; ++x) {
                        const bool valid = d[x] > 1e-12f;
                        n[x] = valid ? (n[x] / d[x]) / adu : 0.f;
                        hit |= valid;
                    }
                }
                if (hit)
                    covered.store(true, std::memory_order_relaxed);
            };
            if (size_t(rows.size()) * size.width >= 256 * 1024)
                cv::parallel_for_(rows, normalize, 8);
            else
                normalize(rows);
        }
    }
    if (!covered.load(std::memory_order_relaxed))
        throw std::runtime_error("月面 Drizzle 没有有效覆盖，请检查帧选择、配准和输出画幅");
    out.used = int(std::count(used.begin(), used.end(), true));
    return out;
}
} // namespace astro
