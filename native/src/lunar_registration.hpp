#pragma once
#include "astro.hpp"

namespace astro {
Alignment alignLunar(const Sequence &, const Settings &, const Progress &);
void estimateChromatic(const Sequence &, const Settings &, Alignment &, const Progress &);

namespace lunar {
void fitLocal(AP &, const Sequence &, const cv::Mat &reference, const std::string &pattern, int side,
              const std::vector<int> &included, const std::vector<Point> &drift,
              const std::vector<double> &alphas);
}
} // namespace astro
