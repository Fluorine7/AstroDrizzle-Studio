#include <optional>
#include "math.hpp"
#include "compact.hpp"
#include <opencv2/imgproc.hpp>
namespace astro {
cv::Mat green(const cv::Mat &raw, const std::string &pattern) {
    cv::Mat plane = asFloat(trackingPlane(raw));
    if (pattern.empty() || raw.channels() == 3)
        return plane;
    cv::Mat result = plane.clone();
    for (int y = 0; y < plane.rows; y++) {
        auto *row = result.ptr<float>(y);
        const float *prev = plane.ptr<float>(std::max(0, y - 1)),
                    *next = plane.ptr<float>(std::min(y + 1, plane.rows - 1)), *src = plane.ptr<float>(y);
        int x = pattern[(y % 2) * 2] == 'G' ? 1 : 0;
        for (; x < plane.cols; x += 2)
            row[x] =
                .25f * (prev[x] + next[x] + src[std::max(0, x - 1)] + src[std::min(x + 1, plane.cols - 1)]);
    }
    return result;
}
template <class Pixel, class Value> static cv::Mat binRaw(const cv::Mat &src, int factor, int depth) {
    cv::Mat result(src.rows / factor, src.cols / factor, depth);
    for (int y = 0; y < result.rows; ++y) {
        auto *dest = result.ptr<Value>(y);
        std::fill(dest, dest + result.cols, Value(0));
        for (int j = 0; j < factor; j++) {
            const Pixel *row = src.ptr<Pixel>(y * factor + j);
            for (int x = 0; x < result.cols; x++) {
                unsigned sum = 0;
                for (int i = 0; i < factor; i++)
                    sum += row[x * factor + i];
                dest[x] += Value(sum);
            }
        }
        for (int x = 0; x < result.cols; x++)
            dest[x] /= Value(factor * factor);
    }
    return result;
}
cv::Mat binMean(const cv::Mat &raw, int factor, bool highPrecision) {
    cv::Mat src = trackingPlane(raw);
    // Integer 2x2 and 4x4 sums are exact in float32. Convert only the binned frame.
    if (src.depth() == CV_8U)
        return highPrecision ? binRaw<uint8_t, double>(src, factor, CV_64F)
                             : binRaw<uint8_t, float>(src, factor, CV_32F);
    if (src.depth() == CV_16U)
        return highPrecision ? binRaw<uint16_t, double>(src, factor, CV_64F)
                             : binRaw<uint16_t, float>(src, factor, CV_32F);
    cv::Mat cropped = src(cv::Rect(0, 0, src.cols / factor * factor, src.rows / factor * factor)),
            converted, result;
    cropped.convertTo(converted, highPrecision ? CV_64F : CV_32F);
    cv::resize(converted, result, {cropped.cols / factor, cropped.rows / factor}, 0, 0, cv::INTER_AREA);
    return result;
}
static cv::Mat windowedSpectrum(const cv::Mat &input, const cv::Mat &window) {
    cv::Mat centered, spectrum;
    input.convertTo(centered, CV_64F);
    centered -= cv::mean(input)[0];
    cv::multiply(centered, window, centered);
    cv::dft(centered, spectrum, cv::DFT_COMPLEX_OUTPUT);
    return spectrum;
}
PhaseReference::PhaseReference(const cv::Mat &ref) {
    const int w = ref.cols, h = ref.rows;
    window.create(ref.size(), CV_64F);
    lowpass.create(ref.size(), CV_64F);
    std::vector<double> wx(w), frequencyX(w);
    for (int x = 0; x < w; x++) {
        wx[x] = hann(x, w);
        double fx = double(std::min(x, w - x)) / w;
        frequencyX[x] = std::exp(-.5 * fx * fx / (.28 * .28));
    }
    for (int y = 0; y < h; y++) {
        double wy = hann(y, h), fy = double(std::min(y, h - y)) / h;
        double frequencyY = std::exp(-.5 * fy * fy / (.28 * .28));
        auto *win = window.ptr<double>(y);
        auto *lp = lowpass.ptr<double>(y);
        for (int x = 0; x < w; x++) {
            win[x] = wy * wx[x];
            lp[x] = frequencyY * frequencyX[x];
        }
    }
    spectrum = windowedSpectrum(ref, window);
}
Point PhaseReference::measure(const cv::Mat &mov) const {
    const int w = mov.cols, h = mov.rows;
    if (w < 8 || h < 8)
        return {};
    cv::Mat r, m = windowedSpectrum(mov, window);
    cv::mulSpectrums(m, spectrum, m, 0, true);
    for (int y = 0; y < h; y++) {
        auto *row = m.ptr<cv::Vec2d>(y);
        const auto *lp = lowpass.ptr<double>(y);
        for (int x = 0; x < w; x++)
            row[x] *= lp[x] / std::max(1e-9, std::hypot(row[x][0], row[x][1]));
    }
    cv::dft(m, r, cv::DFT_INVERSE | cv::DFT_SCALE | cv::DFT_REAL_OUTPUT);
    cv::Point peak;
    cv::minMaxLoc(r, nullptr, nullptr, nullptr, &peak);
    auto value = [&](int x, int y) { return r.at<double>((y + h) % h, (x + w) % w); };
    double middle = value(peak.x, peak.y);
    auto parabola = [&](double a, double b) {
        double denom = a - 2 * middle + b;
        return std::abs(denom) > 1e-12 ? std::clamp(.5 * (a - b) / denom, -.5, .5) : 0.;
    };
    return {
        peak.x - (peak.x > w / 2 ? w : 0) + parabola(value(peak.x - 1, peak.y), value(peak.x + 1, peak.y)),
        peak.y - (peak.y > h / 2 ? h : 0) + parabola(value(peak.x, peak.y - 1), value(peak.x, peak.y + 1))};
}
Point phaseShift(const cv::Mat &ref, const cv::Mat &mov) { return PhaseReference(ref).measure(mov); }
static double lapScore(const cv::Mat &raw, const std::string &pattern, double maxADU) {
    const int w = raw.cols, h = raw.rows;
    int bw = std::min({640, w, std::max(16, w * 7 / 10 / 2 * 2)}),
        bh = std::min({640, h, std::max(16, h * 7 / 10 / 2 * 2)});
    cv::Mat sample;
    trackingPlane(raw)(cv::Rect((w - bw) / 4 * 2, (h - bh) / 4 * 2, bw, bh)).convertTo(sample, CV_64F);
    cv::max(sample, 0, sample);
    double flux = 0, energy = 0;
    if (pattern.empty() || raw.channels() == 3) {
        flux = cv::sum(sample)[0];
        for (int y = 1; y + 1 < bh; y++)
            for (int x = 1; x + 1 < bw; x++) {
                double lap = 4 * sample.at<double>(y, x) - sample.at<double>(y - 1, x) -
                             sample.at<double>(y + 1, x) - sample.at<double>(y, x - 1) -
                             sample.at<double>(y, x + 1);
                energy += lap * lap;
            }
    } else {
        auto grid = sites(pattern);
        for (int y = 0; y + 1 < bh; y += 2)
            for (int x = 0; x + 1 < bw; x += 2) {
                for (int g : {1, 2})
                    flux += sample.at<double>(y + grid[g].y, x + grid[g].x);
                if (y + 3 >= bh || x + 3 >= bw)
                    continue;
                auto g1 = [&](int dy, int dx) {
                    return sample.at<double>(y + grid[1].y + dy, x + grid[1].x + dx);
                };
                double g2 = sample.at<double>(y + grid[2].y, x + grid[2].x + 2 * grid[1].x);
                double lap = 4 * g2 - (g1(0, 0) + g1(0, 2) + g1(2, 0) + g1(2, 2));
                energy += lap * lap;
            }
    }
    return 1000 * std::sqrt(energy) / std::max(flux, 1.e-6 * maxADU);
}
void extract(Sequence &data, const Settings &s, const Progress &observer) {
    if (data.frames.empty())
        throw std::invalid_argument("No input frames");
    if (s.mode != Mode::Lunar)
        return extractCompact(data, s, observer);
    const cv::Size sensor = data.sensor;
    const int w = sensor.width / 2 * 2, h = sensor.height / 2 * 2;
    int side = s.crop == -1 ? std::min(w, h) : s.crop / 2 * 2;
    cv::Size roi = s.crop == -2 ? cv::Size(w, h) : cv::Size(std::min(w, side), std::min(h, side));
    if (roi.width < 8 || roi.height < 8)
        throw std::invalid_argument("Crop too small");
    const int bin = std::max(w, h) > 1024 ? 4 : 2;
    std::optional<PhaseReference> anchor;
    Point anchorShift;
    for (size_t k = 0; k < data.frames.size(); k++) {
        auto &frame = data.frames[k];
        auto binned = binMean(frame.raw, bin, true);
        Point shift{};
        if (!anchor)
            anchor.emplace(binned);
        else {
            Point delta = anchor->measure(binned);
            shift = anchorShift + delta * bin;
            if (cv::norm(delta) > .2 * std::min(binned.rows, binned.cols)) {
                anchor.emplace(binned);
                anchorShift = shift;
            }
        }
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
        frame.raw = s.crop == -2 ? crop : crop.clone();
        frame.lap = lapScore(frame.raw, s.pattern, data.rawMax);
        auto plane = trackingPlane(frame.raw);
        frame.flux = cv::mean(plane)[0];
        cv::minMaxLoc(plane, nullptr, &frame.peak);
        report(observer, int(100 * (k + 1) / data.frames.size()), QStringLiteral("月面提取与追踪"));
    }
}
} // namespace astro
