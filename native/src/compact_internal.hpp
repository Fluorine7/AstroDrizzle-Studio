#pragma once
#include "compact.hpp"
#include "math.hpp"
#include <opencv2/imgproc.hpp>
#include <limits>
#include <numeric>

namespace astro::compact {
inline cv::Mat doubles(const cv::Mat &source) {
    if (source.depth() == CV_64F)
        return source;
    cv::Mat out;
    source.convertTo(out, CV_64F);
    return out;
}
inline double maximum(const cv::Mat &mat) {
    double value;
    cv::minMaxLoc(mat, nullptr, &value);
    return value;
}
inline std::vector<int> uniform(int n, int maxCount) {
    int count = std::min(n, maxCount);
    std::vector<int> indices(count);
    for (int i = 0; i < count; i++)
        indices[i] = int(int64_t(i) * (n - 1) / std::max(1, count - 1));
    return indices;
}
inline std::array<int, 4> siteIds(const std::string &pattern) {
    std::array<int, 4> result{};
    if (!pattern.empty()) {
        auto positions = sites(pattern);
        for (int i = 0; i < 4; i++)
            result[positions[i].y * 2 + positions[i].x] = i;
    }
    return result;
}
inline int channel(int site) { return site == 0 ? 0 : site == 3 ? 2 : 1; }
inline std::vector<double> values(const cv::Mat &mat, const cv::Mat &valid = {}) {
    auto img = doubles(mat);
    std::vector<double> out;
    for (int y = 0; y < img.rows; y++) {
        auto row = img.ptr<double>(y);
        for (int x = 0; x < img.cols; x++)
            if (valid.empty() || valid.at<uchar>(y, x))
                out.push_back(row[x]);
    }
    return out;
}
inline double median(const cv::Mat &m) { return percentile(values(m), .5); }
inline double bilinear(const cv::Mat &img, double x, double y) {
    x = std::clamp(x, 0., double(img.cols - 1));
    y = std::clamp(y, 0., double(img.rows - 1));
    int ix = int(x), iy = int(y), jx = std::min(ix + 1, img.cols - 1), jy = std::min(iy + 1, img.rows - 1);
    double fx = x - ix, fy = y - iy;
    return (1 - fy) * ((1 - fx) * img.at<double>(iy, ix) + fx * img.at<double>(iy, jx)) +
           fy * ((1 - fx) * img.at<double>(jy, ix) + fx * img.at<double>(jy, jx));
}
cv::Mat filter(const cv::Mat &input, double sharp, double wide = 0);
cv::Mat gradient(const cv::Mat &input, bool horizontal);
Point fineShift(const cv::Mat &ref, const cv::Mat &moving, int upsample);
std::vector<double> transitScores(const Sequence &, std::string, const Alignment &, const cv::Mat &,
                                  const Progress &);
void seedTransit(const Sequence &, std::string, const std::vector<int> &, Alignment &, const Progress &);
void refineTransit(const Sequence &, std::string, const std::vector<int> &, Alignment &, const Progress &);
} // namespace astro::compact
