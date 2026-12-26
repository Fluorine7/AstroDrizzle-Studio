#include "analysis.hpp"
#include "compact.hpp"
#include "lunar_registration.hpp"
#include "splat.hpp"
#include <algorithm>
#include <cmath>
#include <chrono>
#include <limits>
#include <stdexcept>

namespace astro {
double rotationMidpoint(const Sequence &seq) {
    double first = std::numeric_limits<double>::infinity(), last = -first;
    for (const auto &frame : seq.frames)
        if (frame.included) {
            first = std::min(first, frame.seconds);
            last = std::max(last, frame.seconds);
        }
    if (!std::isfinite(first) || !std::isfinite(last))
        throw std::invalid_argument("没有有效帧时间");
    return .5 * (first + last);
}

cv::Size automaticOutputSize(cv::Size crop, double scale) {
    auto side = [scale](int input) {
        const double n = std::nearbyint(scale * input);
        if (!(n >= 1 && n <= std::numeric_limits<int>::max()))
            throw std::length_error("输出画幅尺寸超出范围");
        return std::max(64, int(n) / 2 * 2);
    };
    return {side(crop.width), side(crop.height)};
}

int retainedFrameCount(int available, double fraction) {
    if (available <= 0)
        return 0;
    if (!std::isfinite(fraction))
        throw std::invalid_argument("保留比例无效");
    fraction = std::clamp(fraction, .01, 1.);
    // Multiply whole percentages before division so half-frame ties are exact,
    // including fractions supplied as 70 * .01. Keep fractional CLI values.
    const double percent = std::round(fraction * 100);
    const double count = std::abs(fraction * 100 - percent) < 1e-12
                             ? available * percent / 100.
                             : available * fraction;
    return std::max(1, int(std::nearbyint(count)));
}

void retainTopFrames(std::vector<int> &indices, const Sequence &seq, const Alignment *alignment,
                     double fraction) {
    const int count = retainedFrameCount(int(indices.size()), fraction);
    if (count == int(indices.size()))
        return;
    auto score = [&](int k) { return alignment ? alignment->scores.at(k) : seq.frames.at(k).lap; };
    // Preserve compact projection's accumulation order, including ties at the cutoff.
    std::stable_sort(indices.begin(), indices.end(), [&](int a, int b) { return score(a) < score(b); });
    indices.erase(indices.begin(), indices.end() - count);
}

Alignment align(const Sequence &data, const Settings &settings, const Progress &progress) {
    if (data.frames.empty())
        throw std::invalid_argument("No frames to align");
    return settings.mode == Mode::Lunar ? alignLunar(data, settings, progress)
                                        : alignCompact(data, settings, progress);
}
Sampling select(const Sequence &data, const Alignment &alignment, const Settings &settings,
                const Progress &progress) {
    if (!std::isfinite(settings.scale) || settings.scale < 1 || settings.scale > 4 ||
        !std::isfinite(settings.keep) || settings.keep <= 0 || settings.keep > 1)
        throw std::invalid_argument("Invalid output scale or frame fraction");
    if (data.frames.empty() || alignment.shifts.size() != data.frames.size())
        throw std::invalid_argument("Missing frame alignment");
    if (settings.mode != Mode::Lunar)
        return {};
    return selectLunar(data, alignment, settings, progress);
}
namespace {
void applyGrid(Image &result, const Settings &settings, const Progress &progress) {
    const auto start = std::chrono::steady_clock::now();
    suppressBayerGrid(result, settings.scale, settings.gridMode, progress);
    result.gridSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}
} // namespace

Image reprocessGrid(const Image &previous, const Settings &settings, const Progress &progress) {
    if (previous.unfiltered.size() != 3 || settings.mode != Mode::Lunar || settings.pattern.empty())
        throw std::invalid_argument("缺少未滤波的 Bayer 投影");
    Image result = previous;
    result.planes = previous.unfiltered;
    applyGrid(result, settings, progress);
    report(progress, 99, QStringLiteral("重新测量 PSF"));
    measurePsf(result, settings);
    return result;
}

Image project(const Sequence &data, const Alignment &alignment, const Sampling &sampling,
              const Settings &settings, const Progress &progress) {
    if (!std::isfinite(settings.kernelWidth) || settings.kernelWidth <= 0)
        throw std::invalid_argument("Invalid kernel width");
    Image result = settings.mode == Mode::Lunar
                       ? projectLunar(data, alignment, sampling, settings, progress)
                       : projectCompact(data, alignment, settings, progress);
    if (settings.mode == Mode::Lunar && !settings.pattern.empty() &&
        data.frames.front().raw.channels() == 1) {
        if (result.planes.front().total() <= settings.gridCacheBytes / (3 * sizeof(float)))
            result.unfiltered = result.planes;
        try {
            applyGrid(result, settings, progress);
        } catch (const cv::Exception &e) {
            if (result.unfiltered.empty() || e.code != cv::Error::StsNoMem)
                throw;
            // Optional cache allocation failed. Retry in-place from the pristine projection.
            result.planes = std::move(result.unfiltered);
            result.unfiltered.clear();
            applyGrid(result, settings, progress);
        }
    }
    result.coverageStats = weightStats(result);
    measurePsf(result, settings);
    return result;
}
} // namespace astro
