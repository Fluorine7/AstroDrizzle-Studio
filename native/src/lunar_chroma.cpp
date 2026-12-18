#include "splat.hpp"
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace astro {
namespace {
// The Bayer period is two sensor pixels. D has unit gain and zero slope at
// pi/scale, including when the half-period lies between two output samples.
struct GridDifference {
    int a, b;
    float wa = .5f, wb = 0;

    explicit GridDifference(double scale) : a(int(std::floor(scale))), b(int(std::ceil(scale))) {
        if (a != b) {
            const double w = CV_PI / scale;
            const double p = -b * std::sin(b * w), q = a * std::sin(a * w);
            const double norm = p * (1 - std::cos(a * w)) + q * (1 - std::cos(b * w));
            wa = float(p / norm);
            wb = float(q / norm);
        }
    }

    float operator()(const float *z, int stride) const {
        const int i = stride * a, j = stride * b;
        const float d = wa * (*z - .5f * (z[-i] + z[i]));
        return a == b ? d : d + wb * (*z - .5f * (z[-j] + z[j]));
    }

    // Form D² once for the separable 2-D checker detector.
    cv::Mat1f squaredKernel() const {
        cv::Mat1f taps(1, 2 * b + 1, 0.f), squared(1, 4 * b + 1, 0.f);
        taps(b) = wa + wb;
        taps(b - a) = taps(b + a) = -.5f * wa;
        if (a != b)
            taps(0) = taps(2 * b) = -.5f * wb;
        for (int i = 0; i < taps.cols; ++i)
            for (int j = 0; j < taps.cols; ++j)
                squared(i + j) += taps(i) * taps(j);
        return squared;
    }

    float edgeWeight(const float *z, int stride) const {
        // Taper across an 8–16% color-ratio jump. A sharp color boundary
        // or an unstable ratio at the dark limb should not tint its neighbor.
        // Normalize by the pair mean so both sides of a stripe have equal gain.
        auto weight = [z](float other) {
            const float delta = std::abs(other - *z), limit = .04f * (*z + other);
            return delta <= limit ? 1.f : std::max(0.f, 2.f - delta / limit);
        };
        auto pair = [&](int i) { return std::min(weight(z[-i]), weight(z[i])); };
        const float w = pair(a * stride);
        return a == b ? w : std::min(w, pair(b * stride));
    }
};

// The two green sites can leave an alternating error along *both* axes.
// Color ratios cancel common modulation, so remove this component separately.
// H = Dx² Dy² vanishes on any horizontal or vertical line. Two passes of
// (1 - H) flatten the notch around the carrier for slowly varying amplitudes.
void filterChecker(Image &image, const GridDifference &diff, const Progress &progress) {
    const auto &green = image.planes[1];
    const auto taps = diff.squaredKernel();
    const int radius = taps.cols / 2;
    if (green.rows <= 2 * radius || green.cols <= 2 * radius)
        return;
    const auto footprint = cv::getStructuringElement(cv::MORPH_RECT, {taps.cols, taps.cols});
    // Limit scratch to bands, saving the unmodified overlap before each write.
    const int rows = std::clamp((1 << 20) / green.cols, radius, 256);
    cv::Mat1f src, overlap, checker, low, high;
    for (int pass = 0; pass < 2; ++pass) {
        for (int start = radius; start < green.rows - radius; start += rows) {
            report(progress, 99, QStringLiteral("抑制 Bayer 明暗棋盘纹"));
            const int end = std::min(start + rows, green.rows - radius);
            const cv::Range band(start - radius, end + radius);
            green.rowRange(band).copyTo(src);
            if (start > radius)
                overlap.copyTo(src.rowRange(0, radius));
            if (end < green.rows - radius)
                src.rowRange(end - start, end - start + radius).copyTo(overlap);
            for (const auto &weight : image.weights)
                src.setTo(0, weight.rowRange(band) <= 1e-12f);
            cv::erode(src, low, footprint);
            cv::dilate(src, high, footprint);
            cv::sepFilter2D(src, checker, -1, taps, taps);
            cv::parallel_for_(cv::Range(start, end), [&](const cv::Range &range) {
                for (int y = range.start; y < range.end; ++y) {
                    float *r = image.planes[0].ptr<float>(y), *g = image.planes[1].ptr<float>(y),
                          *b = image.planes[2].ptr<float>(y);
                    const int row = y - band.start;
                    const float *lo = low.ptr<float>(row), *hi = high.ptr<float>(row);
                    const float *d = checker.ptr<float>(row);
                    for (int x = radius; x < green.cols - radius; ++x) {
                        if (!(lo[x] > 1e-12f) || !std::isfinite(d[x]))
                            continue;
                        // Protect sharp limbs (30–60% local contrast) and strong
                        // detail (1–2% modulation). A shared gain preserves RGB.
                        const float edge = 2.f - (hi[x] - lo[x]) / (.15f * (hi[x] + lo[x]));
                        const float delta = d[x] / g[x];
                        const float detail = 2.f - 100.f * std::abs(delta);
                        const float gain = 1.f - delta * std::clamp(std::min(edge, detail), 0.f, 1.f);
                        r[x] *= gain;
                        g[x] *= gain;
                        b[x] *= gain;
                    }
                }
            });
        }
    }
}

void filterAxis(Image &image, int channel, bool vertical, const GridDifference &diff,
                const Progress &progress) {
    auto &color = image.planes[channel];
    const auto &green = image.planes[1];
    const int length = vertical ? color.rows : color.cols;
    const int lines = vertical ? color.cols : color.rows;
    if (length <= 4 * diff.b)
        return;

    // Complete, disjoint lines permit in-place updates without seams. Keep both
    // scratch arrays local to a worker and traverse even vertical strips by row.
    const int strip = std::clamp(65536 / length, 1, 128);
    const int blocks = 1 + (lines - 1) / strip;
    auto filter = [&](const cv::Range &range) {
        std::vector<float> ratio(size_t(strip) * length), first(ratio.size());
        for (int block = range.start; block < range.end; ++block) {
            const int start = block * strip, n = std::min(strip, lines - start);
            const int x0 = vertical ? start : 0, y0 = vertical ? 0 : start;
            const int width = vertical ? n : length, height = vertical ? length : n;
            const int stride = vertical ? width : 1;
            for (int y = 0; y < height; ++y) {
                const auto *c = color.ptr<float>(y0 + y) + x0;
                const auto *g = green.ptr<float>(y0 + y) + x0;
                const auto *wc = image.weights[channel].ptr<float>(y0 + y) + x0;
                const auto *wg = image.weights[1].ptr<float>(y0 + y) + x0;
                auto *z = ratio.data() + y * width;
                for (int x = 0; x < width; ++x) {
                    // Invalid samples invalidate the full stencil. Never fill a
                    // coverage hole or propagate a near-black denominator.
                    const bool valid = wc[x] > 1e-12f && wg[x] > 1e-12f && g[x] > 1e-12f &&
                                       c[x] > .125f * g[x] && c[x] < 8.f * g[x];
                    z[x] = valid ? c[x] / g[x] : std::numeric_limits<float>::quiet_NaN();
                }
            }
            const int mx = vertical ? 0 : diff.b, my = vertical ? diff.b : 0;
            for (int y = my; y < height - my; ++y)
                for (int x = mx; x < width - mx; ++x) {
                    const int i = y * width + x;
                    first[i] = diff(ratio.data() + i, stride);
                }
            for (int y = 2 * my; y < height - 2 * my; ++y) {
                auto *c = color.ptr<float>(y0 + y) + x0;
                const auto *g = green.ptr<float>(y0 + y) + x0;
                for (int x = 2 * mx; x < width - 2 * mx; ++x) {
                    const int i = y * width + x;
                    const float d = first[i], d2 = diff(first.data() + i, stride);
                    // 1 - D² leaves smooth color intact. Bound the correction by
                    // the local mean to avoid ringing beside high-contrast edges.
                    if (std::isfinite(d2)) {
                        const float correction = std::clamp(d2, std::min(0.f, d), std::max(0.f, d));
                        c[x] -= g[x] * correction * diff.edgeWeight(ratio.data() + i, stride);
                    }
                }
            }
        }
    };
    for (int start = 0; start < blocks; start += 64) {
        report(progress, 99, QStringLiteral("抑制月面 Bayer 彩格"));
        cv::parallel_for_(cv::Range(start, std::min(start + 64, blocks)), filter);
    }
}
} // namespace

void suppressBayerGrid(Image &image, double scale, const Progress &progress) {
    if (!(scale >= 1 && scale <= 4) || image.planes.size() != 3 || image.weights.size() != 3)
        throw std::invalid_argument("Invalid Bayer reconstruction");
    const GridDifference diff(scale);
    for (int c : {0, 2})
        for (bool vertical : {false, true})
            filterAxis(image, c, vertical, diff, progress);
    filterChecker(image, diff, progress);
    image.gridSuppressed = true;
}
} // namespace astro
