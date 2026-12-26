#pragma once
#include "astro.hpp"

namespace astro {
Alignment alignLunar(const Sequence &, const Settings &, const Progress &);
void estimateChromatic(const Sequence &, const Settings &, Alignment &, const Progress &);

namespace lunar {
inline Point displacement(Point rotation, Point offset) {
    return {rotation.x * offset.x - rotation.y * offset.y, rotation.y * offset.x + rotation.x * offset.y};
}
// Requires the row-major grid and ascending textured indices from placeAPs.
void linkNeighbors(Alignment &, const std::vector<int> &textured, const std::vector<int> &included,
                   const Progress &);
void prepareMotion(const Sequence &, const Settings &, Alignment &, std::vector<Point> &drift,
                   const std::vector<int> &included, const Progress &);
void fitLocal(AP &, const Sequence &, const cv::Mat &reference, const std::string &pattern, int side,
              const std::vector<int> &included, const std::vector<Point> &drift,
              const std::vector<double> &alphas, const std::vector<Point> &rotation = {});
}
} // namespace astro
