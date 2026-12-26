#pragma once
#include "astro.hpp"
namespace astro {
Sampling selectLunar(const Sequence &, const Alignment &, const Settings &, const Progress & = {},
                     const std::vector<int> *sample = nullptr);
Image projectLunar(const Sequence &, const Alignment &, const Sampling &, const Settings &,
                   const Progress &);
void suppressBayerGrid(Image &, double scale, GridMode, const Progress & = {});
bool splat(cv::Mat &num, cv::Mat &den, const cv::Mat &values, const cv::Mat &weights,
           const std::vector<double> &xs, const std::vector<double> &ys, bool rotated, double cosine,
           double sine, const std::string &kernel, double param, double step, double frameWeight);
} // namespace astro
