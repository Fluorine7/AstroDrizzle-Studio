#include "math.hpp"
#include <pocketfft_hdronly.h>

namespace astro {
namespace {
// Keep the original cyclic correlation domain, including prime-length overlap sizes.
pocketfft::shape_t shape(const cv::Mat &plane) { return {size_t(plane.rows), size_t(plane.cols)}; }

pocketfft::stride_t strides(const cv::Mat &mat) {
    return {static_cast<ptrdiff_t>(mat.step[0]), static_cast<ptrdiff_t>(mat.elemSize())};
}

size_t fftThreads(const cv::Mat &plane) {
    return std::clamp<size_t>(plane.total() / (128 * 128), 1, std::clamp(cv::getNumThreads(), 1, 4));
}

cv::Mat windowedSpectrum(const cv::Mat &input, const cv::Mat &window, size_t threads, cv::Mat &centered) {
    input.convertTo(centered, CV_64F);
    centered -= cv::mean(input)[0];
    cv::multiply(centered, window, centered);
    cv::Mat spectrum(input.rows, input.cols / 2 + 1, CV_64FC2);
    pocketfft::r2c(shape(input), strides(centered), strides(spectrum), {0, 1}, pocketfft::FORWARD,
                   centered.ptr<double>(), spectrum.ptr<std::complex<double>>(), 1., threads);
    return spectrum;
}
} // namespace

PhaseReference::PhaseReference(const cv::Mat &ref) {
    const int w = ref.cols, h = ref.rows;
    window.create(ref.size(), CV_64F);
    const int frequencies = w / 2 + 1;
    lowpass.create(h, frequencies, CV_64F);
    std::vector<double> wx(w), frequencyX(frequencies);
    for (int x = 0; x < w; x++)
        wx[x] = hann(x, w);
    for (int x = 0; x < frequencies; x++) {
        double fx = double(x) / w;
        frequencyX[x] = std::exp(-.5 * fx * fx / (.28 * .28));
    }
    for (int y = 0; y < h; y++) {
        double wy = hann(y, h), fy = double(std::min(y, h - y)) / h;
        double frequencyY = std::exp(-.5 * fy * fy / (.28 * .28));
        auto *win = window.ptr<double>(y);
        auto *lp = lowpass.ptr<double>(y);
        for (int x = 0; x < w; x++)
            win[x] = wy * wx[x];
        for (int x = 0; x < frequencies; x++)
            lp[x] = frequencyY * frequencyX[x];
    }
    cv::Mat centered;
    spectrum = windowedSpectrum(ref, window, fftThreads(ref), centered);
}
int PhaseReference::batchSize(const cv::Mat &raw, int bin) {
    // Binned plane, spectrum, correlation and windowed input. Leave headroom
    // for tracking-plane extraction and conversion of non-integer inputs.
    size_t bytes = 40 * size_t(raw.rows / bin) * (raw.cols / bin);
    if (raw.channels() > 1)
        bytes += raw.total() * raw.elemSize1();
    if (raw.depth() != CV_8U && raw.depth() != CV_16U)
        bytes += raw.total() * sizeof(double);
    return int(std::clamp<size_t>((96u << 20) / std::max<size_t>(1, bytes), 1,
                                  std::clamp(cv::getNumThreads(), 1, 8)));
}
Point PhaseReference::measure(const cv::Mat &mov, bool parallel) const {
    const int w = mov.cols, h = mov.rows;
    if (w < 8 || h < 8)
        return {};
    const size_t threads = parallel ? fftThreads(mov) : 1;
    // The forward FFT has consumed its real input before the inverse needs an output.
    cv::Mat r;
    cv::Mat m = windowedSpectrum(mov, window, threads, r);
    cv::mulSpectrums(m, spectrum, m, 0, true);
    auto normalizeRows = [&](const cv::Range &range) {
        for (int y = range.start; y < range.end; ++y) {
            auto *row = m.ptr<cv::Vec2d>(y);
            const auto *lp = lowpass.ptr<double>(y);
            for (int x = 0; x < m.cols; ++x)
                row[x] *= lp[x] / std::max(1e-9, std::hypot(row[x][0], row[x][1]));
        }
    };
    if (parallel && m.total() >= 128 * 128)
        cv::parallel_for_(cv::Range(0, h), normalizeRows, 8);
    else
        normalizeRows(cv::Range(0, h));
    pocketfft::c2r(shape(r), strides(m), strides(r), {0, 1}, pocketfft::BACKWARD,
                   m.ptr<std::complex<double>>(), r.ptr<double>(), 1. / r.total(), threads);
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
} // namespace astro
