#pragma once
#include "astro.hpp"

namespace astro {
cv::Rect planetPreview(const Frame &, double rawMax);
void extractCompact(Sequence &, const Settings &, const Progress &);
Alignment alignCompact(const Sequence &, const Settings &, const Progress &);
Image projectCompact(const Sequence &, const Alignment &, const Settings &, const Progress &);
} // namespace astro
