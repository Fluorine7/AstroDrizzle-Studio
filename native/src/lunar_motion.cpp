#include "lunar_registration.hpp"
#include "analysis.hpp"
#include "math.hpp"
#include <opencv2/imgproc.hpp>

namespace astro::lunar {
namespace {
// A 2x2 cell contains all CFA sites. Keep the templates in this coordinate
// system, with even sensor origins, so the search cannot lock onto CFA phase.
constexpr int half = 24;
constexpr int border = 5;
struct Anchor {
    Point center;
    cv::Mat detail;
};

cv::Mat detailAt(const cv::Mat &raw, cv::Point center, int radius) {
    const int pad = radius + border;
    const cv::Rect rect(2 * (center.x - pad), 2 * (center.y - pad), 4 * pad, 4 * pad);
    if ((rect & cv::Rect({}, raw.size())) != rect)
        return {};
    const cv::Mat plane = binMean(raw(rect), 2, false);
    cv::Mat fine, broad;
    cv::blur(plane, fine, {3, 3});
    cv::blur(plane, broad, {11, 11});
    const cv::Rect inner(border, border, 2 * radius, 2 * radius);
    return fine(inner) - broad(inner);
}

std::vector<Anchor> anchorsFor(const cv::Mat &raw, const std::vector<AP> &aps) {
    std::vector<Point> candidates;
    for (const auto &ap : aps)
        if (ap.textured && !ap.sky)
            candidates.push_back(ap.center);
    std::vector<Anchor> anchors;
    const int count = std::min(40, int(candidates.size()));
    for (int i = 0; i < count; ++i) {
        const cv::Point p = candidates[(2 * i + 1) * candidates.size() / (2 * count)] * .5;
        auto detail = detailAt(raw, p, half);
        if (!detail.empty() && cv::norm(detail, cv::NORM_INF) > 0)
            anchors.push_back({Point(p) * 2, std::move(detail)});
    }
    return anchors;
}

// With field rotation, a full-frame translation often tracks the brightest
// terrain instead of the sensor centre. Estimate the common translation after
// removing each landmark's expected motion, leaving local seeing for fitLocal.
Point refine(const cv::Mat &raw, const std::vector<Anchor> &anchors, Point drift, Point rotation) {
    const Point center(raw.cols * .5, raw.rows * .5);
    const double extent = cv::norm(rotation) * cv::norm(center);
    if (extent < 1.5)
        return drift;
    const int search = std::clamp(int(std::ceil(.5 * extent)) + 3, 6, 32);
    std::vector<double> dx, dy;
    // For larger rotations the edges of a landmark can move by more than
    // a binned pixel. Rotate only the small matching template, never the CFA.
    const bool rotate = cv::norm(rotation) * half > .75;
    const double c = 1 + rotation.x, s = rotation.y, mid = half - .5;
    const cv::Matx23d transform(c, -s, mid * (1 - c + s), s, c, mid * (1 - c - s));
    cv::Mat scores, rotated;
    for (const auto &anchor : anchors) {
        const Point predicted = anchor.center + displacement(rotation, anchor.center - center);
        const cv::Point p = (predicted + drift) * .5;
        auto scene = detailAt(raw, p, half + search);
        if (scene.empty())
            continue;
        if (rotate)
            cv::warpAffine(anchor.detail, rotated, transform, anchor.detail.size(), cv::INTER_LINEAR,
                           cv::BORDER_REFLECT_101);
        cv::matchTemplate(scene, rotate ? rotated : anchor.detail, scores, cv::TM_CCOEFF_NORMED);
        cv::Point peak;
        double best;
        cv::minMaxLoc(scores, nullptr, &best, nullptr, &peak);
        if (best < .7 || peak.x == 0 || peak.y == 0 || peak.x == 2 * search || peak.y == 2 * search)
            continue;
        auto fraction = [&](cv::Point step) {
            const double l = scores.at<float>(peak - step), r = scores.at<float>(peak + step);
            const double curvature = l + r - 2 * best;
            return curvature < -1.e-8 ? .5 * (l - r) / curvature : 0.;
        };
        dx.push_back(2 * (p.x + peak.x - search + fraction({1, 0})) - predicted.x);
        dy.push_back(2 * (p.y + peak.y - search + fraction({0, 1})) - predicted.y);
    }
    if (dx.size() < 5)
        return drift;
    const Point shift(percentile(dx, .5), percentile(dy, .5));
    size_t votes = 0;
    for (size_t i = 0; i < dx.size(); ++i)
        votes += cv::norm(Point(dx[i], dy[i]) - shift) <= 4.;
    return votes >= 4 && 2 * votes > dx.size() ? shift : drift;
}
} // namespace

void prepareMotion(const Sequence &sequence, const Settings &settings, Alignment &alignment,
                   std::vector<Point> &drift, const std::vector<int> &included, const Progress &progress) {
    double rate = settings.rotationRate;
    if (settings.rotationMode == RotationMode::Auto) {
        alignment.automaticRotation = estimateRotation(sequence, alignment, settings,
            [&](int pct, const QString &message) { report(progress, 26 + pct * 5 / 100, message); });
        const auto &estimate = *alignment.automaticRotation;
        rate = estimate.usable ? estimate.rate : 0.;
    }
    if (rate == 0. || included.size() < 2)
        return;
    const auto &reference = sequence.frames[alignment.reference];
    alignment.lunarRotation.resize(sequence.frames.size());
    for (int k : included) {
        const double angle = (sequence.frames[k].seconds - reference.seconds) * rate * (pi / 10800.);
        alignment.lunarRotation[k] = {std::cos(angle) - 1., std::sin(angle)};
    }
    const auto anchors = anchorsFor(reference.raw, alignment.aps);
    if (anchors.size() < 5)
        return;
    constexpr int batch = 16;
    for (int first = 0; first < int(included.size()); first += batch) {
        const int end = std::min(first + batch, int(included.size()));
        cv::parallel_for_(cv::Range(first, end), [&](const cv::Range &r) {
            for (int i = r.start; i < r.end; ++i) {
                const int k = included[i];
                const auto &frame = sequence.frames[k];
                const Point next = refine(frame.raw, anchors, drift[k], alignment.lunarRotation[k]);
                alignment.shifts[k] += next - drift[k];
                drift[k] = next;
            }
        });
        report(progress, 31 + int(5 * end / included.size()), QStringLiteral("校正场旋引起的平移偏差"));
    }
}
} // namespace astro::lunar
