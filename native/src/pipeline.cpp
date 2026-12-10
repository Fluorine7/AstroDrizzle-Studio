#include "analysis.hpp"
#include "compact.hpp"
#include "lunar_registration.hpp"
#include "splat.hpp"
#include <cmath>
#include <stdexcept>

namespace astro {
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
    result.coverageStats = weightStats(result);
    measurePsf(result, settings);
    return result;
}
} // namespace astro
