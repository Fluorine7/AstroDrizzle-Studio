#include "math.hpp"
#include "compact.hpp"
#include <optional>
#include <opencv2/imgproc.hpp>
namespace astro {
cv::Mat green(const cv::Mat &raw, const std::string &pattern) {
    cv::Mat plane = asFloat(trackingPlane(raw));
    if (pattern.empty() || raw.channels() == 3)
        return plane;
    // Only non-green sites are written. Their four neighbours are untouched
    // green sites, or the current sample on a clamped edge.
    if (plane.data == raw.data)
        plane = plane.clone();
    for (int y = 0; y < plane.rows; y++) {
        auto *row = plane.ptr<float>(y);
        const float *prev = plane.ptr<float>(std::max(0, y - 1)),
                    *next = plane.ptr<float>(std::min(y + 1, plane.rows - 1)), *src = plane.ptr<float>(y);
        int x = pattern[(y % 2) * 2] == 'G' ? 1 : 0;
        for (; x < plane.cols; x += 2)
            row[x] =
                .25f * (prev[x] + next[x] + src[std::max(0, x - 1)] + src[std::min(x + 1, plane.cols - 1)]);
    }
    return plane;
}
template <class Pixel, class Value, int FixedFactor = 0>
static cv::Mat binRaw(const cv::Mat &src, int requested = FixedFactor) {
    const int factor = FixedFactor ? FixedFactor : requested;
    cv::Mat result(src.rows / factor, src.cols / factor, cv::traits::Depth<Value>::value);
    auto rows = [&](const cv::Range &range) {
        for (int y = range.start; y < range.end; ++y) {
            auto *dest = result.ptr<Value>(y);
            std::fill(dest, dest + result.cols, Value(0));
            for (int j = 0; j < factor; ++j) {
                const Pixel *row = src.ptr<Pixel>(y * factor + j);
                for (int x = 0; x < result.cols; ++x) {
                    unsigned sum = 0;
                    for (int i = 0; i < factor; ++i)
                        sum += row[x * factor + i];
                    dest[x] += Value(sum);
                }
            }
            for (int x = 0; x < result.cols; ++x)
                dest[x] /= Value(factor * factor);
        }
    };
    const cv::Range allRows(0, result.rows);
    if (src.total() >= 1024 * 1024)
        cv::parallel_for_(allRows, rows, 8);
    else
        rows(allRows);
    return result;
}
template <class Pixel, class Value> static cv::Mat binInteger(const cv::Mat &src, int factor) {
    switch (factor) {
    case 2:
        return binRaw<Pixel, Value, 2>(src);
    case 4:
        return binRaw<Pixel, Value, 4>(src);
    default:
        return binRaw<Pixel, Value>(src, factor);
    }
}
cv::Mat binMean(const cv::Mat &raw, int factor, bool highPrecision) {
    cv::Mat src = trackingPlane(raw);
    if (src.depth() == CV_8U)
        return highPrecision ? binInteger<uint8_t, double>(src, factor) : binInteger<uint8_t, float>(src, factor);
    if (src.depth() == CV_16U)
        return highPrecision ? binInteger<uint16_t, double>(src, factor) : binInteger<uint16_t, float>(src, factor);
    cv::Mat cropped = src(cv::Rect(0, 0, src.cols / factor * factor, src.rows / factor * factor)),
            converted, result;
    cropped.convertTo(converted, highPrecision ? CV_64F : CV_32F);
    cv::resize(converted, result, {cropped.cols / factor, cropped.rows / factor}, 0, 0, cv::INTER_AREA);
    return result;
}
// Compute the small quality sample once while its pixels are hot. No image
// planes, source reads or tracking work are needed for later CFA changes.
void measureSharpness(Frame &frame, const cv::Mat &sample, const std::string &pattern, double rawMax,
                      bool lunar) {
    const int w = sample.cols, h = sample.rows;
    const auto score = [rawMax](double energy, double flux) {
        return 1000 * std::sqrt(energy) / std::max(flux, 1.e-6 * rawMax);
    };
    if (lunar || pattern.empty()) {
        double energy = 0;
        for (int y = 1; y + 1 < h; ++y) {
            const auto *a = sample.ptr<double>(y - 1), *b = sample.ptr<double>(y),
                       *c = sample.ptr<double>(y + 1);
            for (int x = 1; x + 1 < w; ++x) {
                const double lap = 4 * b[x] - a[x] - c[x] - b[x - 1] - b[x + 1];
                energy += lap * lap;
            }
        }
        frame.monoLap = score(energy, cv::sum(sample)[0]);
    }
    if (frame.raw.channels() == 1 && (lunar || !pattern.empty())) {
        for (int gx : {0, 1}) {
            double energy = 0, flux = 0;
            for (int y = 0; y + 1 < h; y += 2) {
                const auto *top = sample.ptr<double>(y), *mid = sample.ptr<double>(y + 1);
                for (int x = 0; x + 1 < w; x += 2) {
                    flux += top[x + gx];
                    flux += mid[x + 1 - gx];
                }
                if (y + 3 >= h)
                    continue;
                const auto *bot = sample.ptr<double>(y + 2);
                for (int x = 0; x + 3 < w; x += 2) {
                    const int i = x + gx;
                    const double lap = 4 * mid[i + 1] - (top[i] + top[i + 2] + bot[i] + bot[i + 2]);
                    energy += lap * lap;
                }
            }
            frame.bayerLap[gx] = score(energy, flux);
        }
    }
    frame.lap = pattern.empty() ? frame.monoLap : frame.bayerLap[sites(pattern)[1].x];
}

bool updateScanPattern(Sequence &data, const Settings &settings) {
    if (data.frames.empty())
        return false;
    const auto &before = data.scanPattern;
    const auto &after = settings.pattern;
    if (before == after)
        return true;
    const bool compact = settings.mode != Mode::Lunar;
    if (data.frames.front().raw.channels() != 1 || (compact && before.empty() != after.empty()))
        return false;
    const auto next = after.empty() ? std::array<cv::Point, 4>{} : sites(after);
    std::array<int, 4> oldIndex{};
    if (compact) {
        // Background samples belong to physical sensor sites, not to colors.
        const auto previous = sites(before);
        for (int i = 0; i < 4; ++i)
            oldIndex[i] = int(std::find(previous.begin(), previous.end(), next[i]) - previous.begin());
    }
    for (auto &frame : data.frames) {
        frame.lap = after.empty() ? frame.monoLap : frame.bayerLap[next[1].x];
        if (compact) {
            const auto levels = frame.background;
            for (int i = 0; i < 4; ++i)
                frame.background[i] = levels[oldIndex[i]];
        }
    }
    data.scanPattern = after;
    return true;
}

static void measureLunar(Frame &frame, const std::string &pattern, double rawMax) {
    const int w = frame.raw.cols, h = frame.raw.rows;
    const int bw = std::min({640, w, std::max(16, w * 7 / 10 / 2 * 2)}),
              bh = std::min({640, h, std::max(16, h * 7 / 10 / 2 * 2)});
    cv::Mat sample;
    trackingPlane(frame.raw(cv::Rect((w - bw) / 4 * 2, (h - bh) / 4 * 2, bw, bh))).convertTo(sample, CV_64F);
    cv::max(sample, 0, sample);
    measureSharpness(frame, sample, pattern, rawMax, true);
}
void extract(Sequence &data, const Settings &s, const Progress &observer) {
    if (data.frames.empty())
        throw std::invalid_argument("No input frames");
    report(observer, 0, QStringLiteral("准备扫描目标帧"));
    if (s.mode != Mode::Lunar)
        return extractCompact(data, s, observer);
    data.scanPattern = data.frames.front().raw.channels() == 1 ? s.pattern : "";
    const cv::Size sensor = data.sensor;
    const int w = sensor.width / 2 * 2, h = sensor.height / 2 * 2;
    int side = s.crop == -1 ? std::min(w, h) : s.crop / 2 * 2;
    cv::Size roi = s.crop == -2 ? cv::Size(w, h) : cv::Size(std::min(w, side), std::min(h, side));
    if (roi.width < 8 || roi.height < 8)
        throw std::invalid_argument("Crop too small");
    const int bin = std::max(w, h) > 1024 ? 4 : 2;
    auto finish = [&](Frame &frame, const cv::Mat &binned, Point shift) {
        frame.centroid = Point(.5 * w, .5 * h) + shift;
        int dx = evenRound(frame.centroid.x - .5 * roi.width),
            dy = evenRound(frame.centroid.y - .5 * roi.height);
        cv::Point o(std::clamp(dx, 0, w - roi.width), std::clamp(dy, 0, h - roi.height));
        frame.origin = o;
        frame.included =
            s.crop == -2 ||
            (frame.centroid.x >= roi.width * .25 && frame.centroid.y >= roi.height * .25 &&
             frame.centroid.x <= w - roi.width * .25 && frame.centroid.y <= h - roi.height * .25 &&
             std::abs(o.x - dx) <= roi.width / 4 && std::abs(o.y - dy) <= roi.height / 4);
        auto crop = frame.raw(cv::Rect(o, roi));
        const bool wholeFrame = crop.size() == frame.raw.size();
        frame.raw = s.crop == -2 || wholeFrame ? crop : crop.clone();
        measureLunar(frame, data.scanPattern, data.rawMax);
        auto plane = trackingPlane(frame.raw);
        // A 2x2 or 4x4 integer block mean is exact in binary. Reuse it only when
        // the blocks cover every pixel of this ROI, including the right/bottom edges.
        const bool exactBins = wholeFrame && (plane.depth() == CV_8U || plane.depth() == CV_16U) &&
                               plane.cols % bin == 0 && plane.rows % bin == 0;
        frame.flux = cv::mean(exactBins ? binned : plane)[0];
        cv::minMaxLoc(plane, nullptr, &frame.peak);
    };
    const int batch = PhaseReference::batchSize(data.frames.front().raw, bin);
    std::vector<cv::Mat> bins(batch);
    std::vector<Point> shifts(batch);
    bins[0] = binMean(data.frames.front().raw, bin, true);
    std::optional<PhaseReference> anchor(std::in_place, bins[0]);
    Point anchorShift{};
    finish(data.frames.front(), bins[0], {});
    bins[0].release();
    const auto progress = [&](size_t done) {
        report(observer, int(100 * done / data.frames.size()), QStringLiteral("月面提取与追踪"));
    };
    progress(1);
    int nextBatch = batch;
    for (size_t start = 1; start < data.frames.size();) {
        const int count = int(std::min<size_t>(nextBatch, data.frames.size() - start));
        auto run = [&](const auto &work) {
            if (count == 1)
                return work(0);
            cv::parallel_for_(
                cv::Range(0, count),
                [&](const cv::Range &range) {
                    for (int i = range.start; i < range.end; ++i)
                        work(i);
                },
                count);
        };
        run([&](int i) {
            bins[i] = binMean(data.frames[start + i].raw, bin, true);
            shifts[i] = anchor->measure(bins[i], count == 1);
        });
        progress(start);
        // Commit tracking decisions in capture order. A large jump invalidates only
        // the speculative measurements after it, not the already binned pixels.
        bool changed = false;
        for (int i = 0; i < count; ++i) {
            const Point delta = changed ? anchor->measure(bins[i]) : shifts[i];
            shifts[i] = anchorShift + delta * bin;
            if (cv::norm(delta) > .2 * std::min(bins[i].rows, bins[i].cols)) {
                anchor.emplace(bins[i]); // Release the old FFT storage before rebuilding.
                anchorShift = shifts[i];
                changed = true;
            }
        }
        run([&](int i) {
            finish(data.frames[start + i], bins[i], shifts[i]);
            bins[i].release();
        });
        // After a jump, establish a stable reference before speculating on a full batch.
        nextBatch = changed ? 1 : std::min(batch, 2 * count);
        start += count;
        progress(start);
    }
}
} // namespace astro
