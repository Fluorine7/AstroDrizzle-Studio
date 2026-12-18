#pragma once
#include "astro.hpp"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace astro {
constexpr double pi = 3.14159265358979323846;
inline int evenRound(double x) { return int(std::nearbyint(x * .5)) * 2; }
inline double hann(int i, int n) { return n == 1 ? 1 : .5 - .5 * std::cos(2 * pi * i / (n - 1)); }
inline double percentile(std::vector<double> data, double fraction) {
    if (data.empty())
        throw std::runtime_error("Empty sample");
    const double position = (data.size() - 1) * fraction;
    const size_t lo = size_t(position), hi = size_t(std::ceil(position));
    std::nth_element(data.begin(), data.begin() + lo, data.end());
    double low = data[lo];
    if (hi == lo)
        return low;
    return low + (position - lo) * (*std::min_element(data.begin() + hi, data.end()) - low);
}
inline cv::Mat trackingPlane(const cv::Mat &raw) {
    if (raw.channels() == 1)
        return raw;
    cv::Mat g;
    cv::extractChannel(raw, g, 1);
    return g;
}
inline cv::Mat asFloat(const cv::Mat &mat) {
    if (mat.depth() == CV_32F)
        return mat;
    cv::Mat output;
    mat.convertTo(output, CV_32F);
    return output;
}
inline std::array<cv::Point, 4> sites(const std::string &pattern) {
    std::array<cv::Point, 4> result{};
    if (pattern != "RGGB" && pattern != "BGGR" && pattern != "GRBG" && pattern != "GBRG")
        throw std::invalid_argument("Invalid Bayer pattern");
    int green = 1;
    for (int i = 0; i < 4; ++i) {
        const int c = pattern[i] == 'R' ? 0 : pattern[i] == 'B' ? 3 : green++;
        result[c] = {i % 2, i / 2};
    }
    return result;
}
cv::Mat green(const cv::Mat &, const std::string &);
void measureSharpness(Frame &, const cv::Mat &sample, const std::string &pattern, double rawMax, bool lunar);
cv::Mat binMean(const cv::Mat &, int, bool);
class PhaseReference {
  public:
    explicit PhaseReference(const cv::Mat &reference);
    Point measure(const cv::Mat &moving, bool parallel = true) const;
    static int batchSize(const cv::Mat &raw, int bin);

  private:
    cv::Mat spectrum, window, lowpass;
};
Point phaseShift(const cv::Mat &, const cv::Mat &);
} // namespace astro
