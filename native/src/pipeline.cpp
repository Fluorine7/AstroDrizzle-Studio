#include "analysis.hpp"
#include "compact.hpp"
#include "lunar_registration.hpp"
#include "splat.hpp"
#include <algorithm>
#include <cmath>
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
Image project(const Sequence &data, const Alignment &alignment, const Sampling &sampling,
              const Settings &settings, const Progress &progress) {
    if (!std::isfinite(settings.kernelWidth) || settings.kernelWidth <= 0)
        throw std::invalid_argument("Invalid kernel width");
    Image result = settings.mode == Mode::Lunar
                       ? projectLunar(data, alignment, sampling, settings, progress)
                       : projectCompact(data, alignment, settings, progress);
    if (settings.mode == Mode::Lunar && settings.suppressBayerGrid && !settings.pattern.empty() &&
        data.frames.front().raw.channels() == 1)
        suppressBayerGrid(result, settings.scale, progress);
    result.coverageStats = weightStats(result);
    measurePsf(result, settings);
    return result;
}
} // namespace astro
