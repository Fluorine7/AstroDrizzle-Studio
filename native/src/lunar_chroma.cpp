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

// Test at the actual output frequency, including non-integer magnifications.
// Reject isolated peaks by comparing to energy outside the carrier and by
// requiring a second detection in a neighboring tile. No full-size masks.
struct Response {
    double real = 0, imag = 0, energy = 0, absolute = 0;
    void add(double v, double c, double s) {
        real += v * c;
        imag += v * s;
        energy += v * v;
        absolute += std::abs(v);
    }
    bool coherent(int n) const {
        const double power = real * real + imag * imag;
        // A step edge can be coherent across a whole tile column. Its response
        // lives in just two short bands, unlike a repeating CFA pattern.
        return absolute * absolute > .23 * n * energy && power > .045 * n * energy &&
               power > (n * .00016) * (n * .00016);
    }
};

struct GridMap {
    cv::Mat1f cells;
    int side = 0;
    bool active = false;
    float gain(int x, int y) const {
        if (cells.empty())
            return 1.f; // Forced mode
        const float u = std::max(0.f, (x + .5f) / side - .5f);
        const float v = std::max(0.f, (y + .5f) / side - .5f);
        const int i = int(u), j = int(v);
        const int right = std::min(i + 1, cells.cols - 1);
        auto row = [&](int r) { return cells(r, i) + (u - i) * (cells(r, right) - cells(r, i)); };
        const float a = row(j);
        return a + (v - j) * (row(std::min(j + 1, cells.rows - 1)) - a);
    }
};
using Maps = std::array<GridMap, 5>; // Rx, Ry, Bx, By, diagonal green

// Opposing differences suppress smooth slopes. The mixed green difference
// vanishes for horizontal and vertical lines, even at the sensor frequency.
void detectGrid(Image &im, double scale, Maps &maps, const Progress &progress) {
    const auto &g = im.planes[1];
    const int side = int(std::round(16 * scale)), h = int(std::round(scale));
    const cv::Size shape((g.cols + side - 1) / side, (g.rows + side - 1) / side);
    cv::Mat1b valid(shape, uchar(0));
    for (auto &m : maps) {
        m.side = side;
        m.cells = cv::Mat1f(shape, 0.f);
    }
    std::vector<double> cs(side), sn(side);
    for (int i = 0; i < side; ++i) {
        cs[i] = std::cos(CV_PI * i / scale);
        sn[i] = std::sin(CV_PI * i / scale);
    }
    // Stratify both axes independently. On a 64 px tile, always taking the
    // first pixel in each 2x2 cell aliases 3pi/4 onto the Bayer carrier pi/4.
    // Reuse deterministic offsets so parallelism cannot affect decisions.
    const int samples = std::min(32, side);
    std::vector<cv::Point> offsets;
    offsets.reserve(samples * samples);
    cv::RNG jitter(0x435641);
    auto position = [&](int i) {
        const int lo = i * side / samples, hi = (i + 1) * side / samples;
        return hi - lo == 1 ? lo : jitter.uniform(lo, hi);
    };
    for (int j = 0; j < samples; ++j)
        for (int i = 0; i < samples; ++i) {
            const int x = position(i), y = position(j);
            if (x >= h && x + h < side && y >= h && y + h < side)
                offsets.emplace_back(x, y);
        }
    auto scan = [&](const cv::Range &range) {
        for (int ty = range.start; ty < range.end; ++ty) {
            for (int tx = 0; tx < shape.width; ++tx) {
                Response r[6];
                int count = 0;
                for (const auto &offset : offsets) {
                    const int dx = offset.x, dy = offset.y;
                    const int x = tx * side + dx, y = ty * side + dy;
                    if (x + h >= g.cols || y + h >= g.rows)
                        continue;
                    // Center, left, right, up, down, lower-right.
                    const int xx[] = {x, x - h, x + h, x, x, x + h};
                    const int yy[] = {y, y, y, y - h, y + h, y + h};
                    float a[3][6];
                    bool ok = true;
                    for (int c = 0; c < 3 && ok; ++c) {
                        for (int k = 0; k < (c == 1 ? 6 : 5); ++k) {
                            const float z = im.planes[c].at<float>(yy[k], xx[k]);
                            if (!(z > 1.e-5f && z < .995f &&
                                  im.weights[c].at<float>(yy[k], xx[k]) > 1.e-12f) ||
                                (k && std::abs(z - a[c][0]) > .15f * (z + a[c][0]))) {
                                ok = false;
                                break;
                            }
                            a[c][k] = z;
                        }
                    }
                    if (!ok)
                        continue;
                    ++count;
                    const double cx = cs[dx], sx = sn[dx], cy = cs[dy], sy = sn[dy];
                    for (int c : {0, 2}) {
                        for (int k = 0; k < 5; ++k)
                            a[c][k] /= a[1][k];
                        auto diff = [&](int k) {
                            return (.5 * a[c][0] - .25 * (a[c][k] + a[c][k + 1])) / a[c][0];
                        };
                        r[c].add(diff(1), cx, sx);
                        r[c + 1].add(diff(3), cy, sy);
                    }
                    const auto *p = a[1];
                    const double d = .25 * ((p[0] - p[2]) - (p[4] - p[5])) / p[0];
                    r[4].add(d, cx * cy - sx * sy, sx * cy + cx * sy);
                    r[5].add(d, cx * cy + sx * sy, sx * cy - cx * sy);
                }
                if (count < samples * samples / 2)
                    continue;
                valid(ty, tx) = 1;
                for (int i = 0; i < 4; ++i)
                    maps[i].cells(ty, tx) = r[i].coherent(count);
                // Require both diagonals to avoid mistaking a single diagonal line for a checker.
                maps[4].cells(ty, tx) = r[4].coherent(count) && r[5].coherent(count);
            }
        }
    };
    for (int row = 0; row < shape.height; row += 32) {
        report(progress, 98, QStringLiteral("检测 Bayer 彩纹和明暗棋盘纹"));
        cv::parallel_for_(cv::Range(row, std::min(row + 32, shape.height)), scan);
    }
    im.gridTiles = cv::countNonZero(valid);
    cv::Mat1f colors(shape, 0.f);
    for (int i = 0; i < 5; ++i) {
        auto &m = maps[i];
        cv::Mat1f count;
        cv::boxFilter(m.cells, count, -1, {3, 3}, {-1, -1}, false, cv::BORDER_CONSTANT);
        m.cells.setTo(0, count < 2.f);
        // A coherent cluster extends across a tile edge even when the local
        // phase reverses. Bridge only well-supported gaps, never missing data.
        cv::boxFilter(m.cells, count, -1, {3, 3}, {-1, -1}, false, cv::BORDER_CONSTANT);
        m.cells.setTo(1, (count >= 4.f) & (valid != 0));
        m.active = cv::countNonZero(m.cells) != 0;
        if (i < 4)
            colors += m.cells;
    }
    im.colorTiles = cv::countNonZero(colors);
    im.checkerTiles = cv::countNonZero(maps[4].cells);
}

// The two green sites can leave an alternating error along *both* axes.
// Color ratios cancel common modulation, so remove this component separately.
// H = Dx² Dy² vanishes on any horizontal or vertical line. Two passes of
// (1 - H) flatten the notch around the carrier for slowly varying amplitudes.
void filterChecker(Image &image, const GridDifference &diff, const GridMap &map, const Progress &progress) {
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
                        const float gain =
                            1.f - map.gain(x, y) * delta * std::clamp(std::min(edge, detail), 0.f, 1.f);
                        r[x] *= gain;
                        g[x] *= gain;
                        b[x] *= gain;
                    }
                }
            });
        }
    }
}

void filterAxis(Image &image, int channel, bool vertical, const GridDifference &diff, const GridMap &map,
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
                        c[x] -= g[x] * correction * diff.edgeWeight(ratio.data() + i, stride) *
                                map.gain(x0 + x, y0 + y);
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

void suppressBayerGrid(Image &image, double scale, GridMode mode, const Progress &progress) {
    if (!(scale >= 1 && scale <= 4) || image.planes.size() != 3 || image.weights.size() != 3)
        throw std::invalid_argument("Invalid Bayer reconstruction");
    image.gridSuppressed = image.colorGrid = image.checkerGrid = false;
    image.gridTiles = image.colorTiles = image.checkerTiles = 0;
    if (mode == GridMode::Off) {
        image.gridInfo = QStringLiteral("已手动关闭 Bayer 格纹抑制");
        return;
    }
    const GridDifference diff(scale);
    Maps maps;
    if (mode == GridMode::Auto)
        detectGrid(image, scale, maps, progress);
    else
        for (auto &m : maps)
            m.active = true;
    const auto size = image.planes[1].size();
    // Off and a clean Auto result share all channels. Detach only channels
    // about to be written, keeping the original and the previous preview intact.
    if (!image.unfiltered.empty()) {
        for (int c = 0; c < 3; ++c) {
            if (maps[4].active || (c != 1 && (maps[c].active || maps[c + 1].active))) {
                report(progress, 98, QStringLiteral("准备格纹处理"));
                image.planes[c] = image.planes[c].clone();
            }
        }
    }
    for (int c : {0, 2}) {
        for (bool vertical : {false, true}) {
            const auto &map = maps[c + int(vertical)];
            if (map.active && (vertical ? size.height : size.width) > 4 * diff.b) {
                filterAxis(image, c, vertical, diff, map, progress);
                image.colorGrid = true;
            }
        }
    }
    if (maps[4].active && std::min(size.width, size.height) > 4 * diff.b) {
        filterChecker(image, diff, maps[4], progress);
        image.checkerGrid = true;
    }
    image.gridSuppressed = image.colorGrid || image.checkerGrid;
    if (!image.gridSuppressed)
        image.gridInfo = image.gridTiles < 2 ? QStringLiteral("有效采样区域不足，已跳过格纹抑制")
                                             : QStringLiteral("未检出可靠的 Bayer 格纹，保留原始细节");
    else {
        QStringList types;
        if (image.colorGrid)
            types << QStringLiteral("彩色条纹");
        if (image.checkerGrid)
            types << QStringLiteral("明暗棋盘纹");
        image.gridInfo = (mode == GridMode::Auto ? QStringLiteral("自动按区域抑制 Bayer ")
                                                 : QStringLiteral("已手动启用 Bayer ")) +
                         types.join("和");
    }
}
} // namespace astro
