#pragma once
#include "astro.hpp"

namespace astro::compact {
void smoothChroma(Image &, double);
bool blendDetail(Image &, cv::Rect, const std::array<cv::Mat, 2> &, const std::array<cv::Mat, 2> &, double,
                 double);
} // namespace astro::compact
