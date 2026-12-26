#include "compact_detail.hpp"
#include "compact_internal.hpp"

namespace astro::compact {
namespace {
cv::Mat clip(const cv::Mat &input, double min = 0, double max = 1) {
    cv::Mat output;
    cv::max(input, min, output);
    cv::min(output, max, output);
    return output;
}
} // namespace
void smoothChroma(Image &image, double scale) {
    auto &green = image.planes[1];
    double peak = maximum(green);
    if (!std::isfinite(peak) || peak <= 1.e-8)
        return;
    double threshold = .025 * peak, sigma = 2 * scale / 2.35482;
    int halo = int(std::ceil(3 * sigma));
    int x0 = green.cols, x1 = -1, y0 = green.rows, y1 = -1;
    for (int y = 0; y < green.rows; y++)
        for (int x = 0; x < green.cols; x++)
            if (green.at<float>(y, x) > threshold) {
                x0 = std::min(x0, x);
                x1 = std::max(x1, x);
                y0 = std::min(y0, y);
                y1 = std::max(y1, y);
            }
    if (x1 < x0)
        return;
    cv::Rect roi = cv::Rect(x0 - halo, y0 - halo, x1 - x0 + 1 + 2 * halo, y1 - y0 + 1 + 2 * halo) &
                   cv::Rect({}, green.size());
    cv::Mat valid = (image.weights[0](roi) > 1.e-12) & (image.weights[1](roi) > 1.e-12) &
                    (image.weights[2](roi) > 1.e-12);
    std::array<cv::Mat, 3> smooth;
    for (int c = 0; c < 3; c++) {
        cv::Mat src = image.planes[c](roi).clone();
        src.setTo(0, valid == 0);
        cv::GaussianBlur(src, smooth[c], {2 * halo + 1, 2 * halo + 1}, sigma, sigma, cv::BORDER_REPLICATE);
    }
    cv::Mat strength = clip((smooth[1] - threshold) / (.08 * peak));
    strength.setTo(0, valid == 0);
    if (!cv::countNonZero(strength))
        return;
    image.chromaSmoothed = true;
    for (int c : {0, 2}) {
        auto dest = image.planes[c](roi);
        cv::Mat ratio = smooth[c] / cv::max(smooth[1], threshold);
        dest += strength.mul(green(roi).mul(ratio) - dest);
    }
}
bool blendDetail(Image &image, cv::Rect roi, const std::array<cv::Mat, 2> &nums,
                 const std::array<cv::Mat, 2> &dens, double scale, double rawMax) {
    if (std::min(roi.height, roi.width) < 2)
        return false;
    auto base = doubles(image.planes[image.planes.size() == 3 ? 1 : 0](roi));
    auto observed = [&](cv::Mat num, cv::Mat den) {
        auto d = doubles(den);
        cv::Mat relative = d / std::max(1.e-12, cv::mean(d)[0]);
        cv::Mat signal = doubles(num) / cv::max(d, 1.e-24) / rawMax;
        base.copyTo(signal, relative <= .12);
        return std::make_pair(signal, clip((relative - .12) / .50));
    };
    auto [anchor, aw] = observed(nums[0], dens[0]);
    auto [support, sw] = observed(nums[1], dens[1]);
    auto [lucky, lw] = observed(nums[0] + nums[1], dens[0] + dens[1]);
    cv::Mat coverage = aw.mul(sw).mul(lw);
    if (!cv::countNonZero(coverage))
        return false;
    auto luminance = filter(base, .95 * scale);
    double peak = maximum(luminance);
    if (peak <= 1.e-8)
        return false;
    cv::Mat gx = gradient(luminance, true) * scale, gy = gradient(luminance, false) * scale;
    cv::Mat normalizer = cv::max(luminance, .095 * peak);
    cv::Mat power = (gx.mul(gx) + gy.mul(gy)) / normalizer.mul(normalizer), edge;
    cv::sqrt(cv::max(filter(power, .55 * scale), 0), edge);
    edge = clip((edge - .055) / .07);
    auto band = [&](const cv::Mat &mat) { return filter(mat, .82 * scale, 3 * scale); };
    auto bd = band(base), ld = band(lucky), ad = band(anchor), sd = band(support);
    cv::Mat shared = cv::max(filter(ad.mul(sd), 1.5 * scale), 0);
    cv::Mat diff = ad - sd, disag = cv::max(filter(diff.mul(diff), 1.5 * scale), 0);
    cv::Mat trust = shared / cv::max(shared + .70 * disag, 1.e-12);
    // Agreement is symmetric. Avoid injecting a feature unique to the
    // highest-ranked exposure or a local reversal at the edge of a mask.
    cv::Mat correction = trust.mul(ld - bd);
    correction.setTo(0, ad.mul(sd) <= 0);
    cv::Mat delta = correction.mul(coverage).mul(clip((luminance / peak - .025) / .085)).mul(edge);
    for (int y = 0; y < delta.rows; y++)
        for (int x = 0; x < delta.cols; x++) {
            int distance = std::min({x, y, delta.cols - 1 - x, delta.rows - 1 - y});
            delta.at<double>(y, x) *= std::clamp(distance / std::max(4 * scale, 1.), 0., 1.);
        }
    if (maximum(cv::abs(delta)) <= 1.e-8 * peak)
        return false;
    cv::Mat factor = cv::max(1 + delta / cv::max(base, .02 * peak), 0);
    for (auto &plane : image.planes) {
        auto region = plane(roi);
        cv::Mat adjusted = doubles(region).mul(factor);
        adjusted.convertTo(region, CV_32F);
    }
    return true;
}
} // namespace astro::compact
