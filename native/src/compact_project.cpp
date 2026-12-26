#include "compact_internal.hpp"
#include "compact_detail.hpp"
#include "splat.hpp"
#include <set>

namespace astro {
using namespace compact;
Image projectCompact(const Sequence &data, const Alignment &ar, const Settings &s,
                     const Progress &observer) {
    size_t n = data.frames.size();
    if (!n || ar.scores.size() != n || ar.shifts.size() != n || ar.alphas.size() != n)
        throw std::invalid_argument("配准结果与输入序列不匹配");
    if (!std::isfinite(s.scale) || s.scale <= 0 || !std::isfinite(s.keep) ||
        !std::isfinite(s.kernelWidth) || s.kernelWidth <= 0)
        throw std::invalid_argument("投影参数无效");
    int h = data.frames[0].raw.rows, w = data.frames[0].raw.cols;
    const auto out = s.outputSize == cv::Size{} ? automaticOutputSize({w, h}, s.scale) : s.outputSize;
    if (out.empty())
        throw std::invalid_argument("输出画幅无效");
    Image result;
    auto &selected = result.selectedFrames;
    for (int i = 0; i < int(n); i++)
        if (data.frames[i].included)
            selected.push_back(i);
    if (selected.empty())
        throw std::invalid_argument("没有可用帧");
    retainTopFrames(selected, data, &ar, s.keep);
    const size_t keep = selected.size();
    std::vector<double> score;
    for (int k : selected)
        score.push_back(ar.scores[k]);
    double scoreMedian = percentile(score, .5);
    bool rgb = data.frames[0].raw.channels() == 3, bayer = !s.pattern.empty() && !rgb;
    int planes = (rgb || bayer) ? 3 : 1;
    for (int c = 0; c < planes; c++) {
        result.planes.push_back(cv::Mat::zeros(out, CV_32F));
        result.weights.push_back(cv::Mat::zeros(out, CV_32F));
    }
    std::vector<int> layers(n, -1);
    int padX = std::max(0, (out.width - int(std::nearbyint(s.scale * std::min(w, 224)))) / 2);
    int padY = std::max(0, (out.height - int(std::nearbyint(s.scale * std::min(h, 224)))) / 2);
    cv::Rect detailROI(padX, padY, out.width - 2 * padX, out.height - 2 * padY);
    std::array<cv::Mat, 2> numer, denom;
    int detailC = planes == 3 ? 1 : 0;
    if (s.preserveDetail && s.mode == Mode::Transit && keep >= 3) {
        auto lucky = selected;
        std::sort(lucky.begin(), lucky.end());
        std::stable_sort(lucky.begin(), lucky.end(),
                         [&](int a, int b) { return ar.scores[a] > ar.scores[b]; });
        // Compare two disjoint groups with similar quality and coverage.
        // A single sharp but noisy frame must not drive all fine structure.
        for (size_t i = 0; i < std::min(size_t(6), lucky.size()); i++)
            layers[lucky[i]] = int(i % 2);
        for (int i : {0, 1}) {
            numer[i] = cv::Mat::zeros(detailROI.size(), CV_32F);
            denom[i] = cv::Mat::zeros(detailROI.size(), CV_32F);
        }
    }
    const double middle = rotationMidpoint(data);
    auto &angles = result.projectionAngles;
    angles.reserve(n);
    for (const auto &frame : data.frames)
        angles.push_back(s.correctionDegrees(frame.seconds, middle));
    const bool rotated = std::any_of(selected.begin(), selected.end(),
                                     [&](int k) { return std::abs(angles[k]) > 1.e-4; });
    if (!rotated)
        std::fill(angles.begin(), angles.end(), 0.);
    const int stride = bayer ? 2 : 1;
    auto mosaic = bayer ? sites(s.pattern) : std::array<cv::Point, 4>{};
    std::set<int> detailUsed;
    std::vector<double> xs, ys;
    xs.reserve(w);
    ys.reserve(h);
    cv::Mat samples, maskBuffer;
    for (size_t j = 0; j < selected.size(); j++) {
        int k = selected[j];
        auto &f = data.frames[k];
        auto raw = doubles(f.raw);
        Point center = ar.shifts[k] - f.origin;
        double norm = s.normalize ? std::max(ar.alphas[k], .001) : 1;
        double theta = angles[k] * pi / 180, ct = std::cos(theta), st = std::sin(theta);
        double fw = s.qualityWeights ? std::clamp(1 + .35 * (ar.scores[k] - scoreMedian), .4, 1.8) : 1;
        for (int site = 0; site < (bayer ? 4 : planes); site++) {
            int c = bayer ? channel(site) : site;
            cv::Point offset = bayer ? mosaic[site] : cv::Point{};
            Point dispersion = bayer && s.correctColor ? ar.colorOffset[c] : Point{};
            xs.clear();
            ys.clear();
            for (int x = offset.x; x < w; x += stride)
                xs.push_back((x - center.x - dispersion.x) * s.scale + (rotated ? 0 : out.width * .5));
            for (int y = offset.y; y < h; y += stride)
                ys.push_back((y - center.y - dispersion.y) * s.scale + (rotated ? 0 : out.height * .5));
            samples.create(int(ys.size()), int(xs.size()), rotated ? CV_64F : CV_32F);
            cv::Mat weights;
            if (!f.mask.empty()) {
                maskBuffer.create(samples.size(), CV_32F);
                weights = maskBuffer;
            }
            double background = rgb ? f.rgbBackground[c] : f.background[site];
            for (int i = 0; i < samples.rows; i++) {
                int y = offset.y + i * stride;
                auto src = raw.ptr<double>(y);
                for (int l = 0; l < samples.cols; l++) {
                    int x = offset.x + l * stride;
                    double value = src[rgb ? 3 * x + c : x] - background;
                    if (rotated)
                        samples.at<double>(i, l) = value / norm;
                    else
                        samples.at<float>(i, l) = float(value * float(1 / norm));
                    if (!weights.empty())
                        weights.at<float>(i, l) = f.mask.at<uchar>(y, x) ? 1.f : 0.f;
                }
            }
            splat(result.planes[c], result.weights[c], samples, weights, xs, ys, rotated, ct, st, s.kernel,
                  s.kernelWidth, s.scale, fw);
            int layer = layers[k];
            if (layer >= 0 && c == detailC) {
                if (!rotated) {
                    for (double &x : xs)
                        x -= padX;
                    for (double &y : ys)
                        y -= padY;
                }
                if (splat(numer[layer], denom[layer], samples, weights, xs, ys, rotated, ct, st, "gaussian",
                          .40, s.scale, 1))
                    detailUsed.insert(k);
            }
        }
        report(observer, int(90 * (j + 1) / keep), QStringLiteral("原始像素 Drizzle 投影"));
    }
    for (int c = 0; c < planes; c++) {
        auto &img = result.planes[c];
        auto &weight = result.weights[c];
        if (!(maximum(weight) > 1.e-12)) {
            if (planes == 1)
                throw std::runtime_error("重建无有效覆盖");
            throw std::runtime_error(std::string(1, "RGB"[c]) + " 通道无有效覆盖，请检查掩膜和输出画幅");
        }
        cv::divide(img, weight, img);
        img.setTo(0, weight <= 1.e-12);
        img /= float(std::max(data.rawMax, 1.e-6));
    }
    result.used = int(keep);
    if (s.mode == Mode::Transit && s.smoothChroma && bayer && s.correctColor)
        smoothChroma(result, s.scale);
    if (detailUsed.size() >= 3 && blendDetail(result, detailROI, numer, denom, s.scale, data.rawMax))
        result.detailFrames = int(detailUsed.size());
    return result;
}
} // namespace astro
