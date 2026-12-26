#include "compact_internal.hpp"

namespace astro::compact {
cv::Mat gradient(const cv::Mat &input, bool horizontal) {
    cv::Mat out(input.size(), CV_64F);
    for (int y = 0; y < input.rows; y++)
        for (int x = 0; x < input.cols; x++) {
            int ax = horizontal ? std::max(0, x - 1) : x,
                bx = horizontal ? std::min(x + 1, input.cols - 1) : x;
            int ay = horizontal ? y : std::max(0, y - 1),
                by = horizontal ? y : std::min(y + 1, input.rows - 1);
            out.at<double>(y, x) =
                (input.at<double>(by, bx) - input.at<double>(ay, ax)) / std::max(1, bx - ax + by - ay);
        }
    return out;
}
cv::Mat filter(const cv::Mat &input, double sharp, double wide) {
    cv::Mat spec, out;
    cv::dft(doubles(input), spec, cv::DFT_COMPLEX_OUTPUT);
    for (int y = 0; y < input.rows; y++) {
        double fy = double(std::min(y, input.rows - y)) / input.rows;
        for (int x = 0; x < input.cols; x++) {
            double fx = double(std::min(x, input.cols - x)) / input.cols;
            double decay = -2 * pi * pi * (fy * fy + fx * fx);
            spec.at<cv::Vec2d>(y, x) *=
                std::exp(decay * sharp * sharp) - (wide > 0 ? std::exp(decay * wide * wide) : 0.);
        }
    }
    cv::dft(spec, out, cv::DFT_INVERSE | cv::DFT_SCALE | cv::DFT_REAL_OUTPUT);
    return out;
}
Point fineShift(const cv::Mat &ref, const cv::Mat &moving, int upsample) {
    int h = ref.rows, w = ref.cols;
    cv::Mat window(h, w, CV_64F);
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++)
            window.at<double>(y, x) = hann(y, h) * hann(x, w);
    auto spectrum = [&](const cv::Mat &data) {
        cv::Mat spec;
        cv::dft((doubles(data) - cv::mean(data)[0]).mul(window), spec, cv::DFT_COMPLEX_OUTPUT);
        return spec;
    };
    cv::Mat cp, cc;
    cv::mulSpectrums(spectrum(ref), spectrum(moving), cp, 0, true);
    cv::dft(cp, cc, cv::DFT_INVERSE | cv::DFT_SCALE | cv::DFT_REAL_OUTPUT);
    cv::Point peak;
    cv::minMaxLoc(cc, nullptr, nullptr, nullptr, &peak);
    if (peak.x > w / 2)
        peak.x -= w;
    if (peak.y > h / 2)
        peak.y -= h;
    const int points = 2 * upsample + 1;
    auto waves = [&](int n, int center) {
        cv::Mat mat(points, n, CV_64FC2);
        for (int i = 0; i < points; i++)
            for (int f = 0; f < n; f++) {
                double freq = double(f < (n + 1) / 2 ? f : f - n) / n;
                double angle = 2 * pi * (center + (i - upsample) / double(upsample)) * freq;
                mat.at<cv::Vec2d>(i, f) = {std::cos(angle), std::sin(angle)};
            }
        return mat;
    };
    cv::Mat ey = waves(h, peak.y), ex = waves(w, peak.x), intermediate, fit, real;
    cv::gemm(ey, cp, 1, {}, 0, intermediate);
    cv::gemm(intermediate, ex, 1, {}, 0, fit, cv::GEMM_2_T);
    cv::extractChannel(fit, real, 0);
    cv::Point best;
    cv::minMaxLoc(real, nullptr, nullptr, nullptr, &best);
    return {-(peak.x + (best.x - upsample) / double(upsample)),
            -(peak.y + (best.y - upsample) / double(upsample))};
}

namespace {
cv::Mat target(const Frame &f, const std::string &pattern) {
    cv::Mat raw = green(f.raw, pattern);
    cv::Mat src = raw - (pattern.empty() ? f.background[0] : (f.background[1] + f.background[2]) * .5);
    if (!f.mask.empty())
        src.setTo(0, f.mask == 0);
    return src;
}
cv::Mat centered(const cv::Mat &raw, Point center) {
    auto src = doubles(raw);
    cv::Mat out = cv::Mat::zeros(src.size(), CV_64F);
    for (int y = 0; y < src.rows; y++)
        for (int x = 0; x < src.cols; x++) {
            double sx = x + center.x - src.cols * .5, sy = y + center.y - src.rows * .5;
            if (sx >= 0 && sy >= 0 && sx <= src.cols - 1 && sy <= src.rows - 1)
                out.at<double>(y, x) = bilinear(src, sx, sy);
        }
    return out;
}
cv::Mat features(const Frame &f, Point shift, std::string pattern, double maxADU, double sharp,
                 double wide) {
    auto src = target(f, pattern);
    cv::Mat log;
    cv::log(1 + 8 * cv::max(src / maxADU - .015, 0), log);
    auto image = filter(centered(log, shift - f.origin), sharp, wide);
    double norm = cv::norm(image);
    if (norm > 1.e-12)
        image /= norm;
    else
        image.setTo(0);
    return image;
}
double coherence(const Sequence &ds, const std::vector<int> &inc, const std::string &pattern,
                 const std::vector<Point> &shifts, const Progress &obs) {
    cv::Mat sum = cv::Mat::zeros(ds.frames[0].raw.size(), CV_64F);
    int count = 0;
    for (int k : inc) {
        report(obs, 78, QStringLiteral("核对帧间共有结构"));
        auto signal = features(ds.frames[k], shifts[k], pattern, ds.rawMax, 1., 7.);
        if (cv::countNonZero(signal)) {
            sum += signal;
            ++count;
        }
    }
    return count ? cv::norm(sum) / count : 0.;
}
} // namespace
void seedTransit(const Sequence &ds, std::string pattern, const std::vector<int> &inc, Alignment &align,
                 const Progress &obs) {
    if (inc.size() < 2)
        return;
    auto silhouette = [&](int i) {
        auto &f = ds.frames[i];
        auto source = target(f, pattern);
        cv::Mat shape;
        cv::sqrt(cv::max(source - std::max(.015 * ds.rawMax, .06 * maximum(source)), 0), shape);
        return centered(shape, align.shifts[i] - f.origin);
    };
    auto lo = inc.begin() + inc.size() / 4, hi = inc.end() - inc.size() / 4;
    int index =
        *std::max_element(lo, hi, [&](int a, int b) { return ds.frames[a].lap < ds.frames[b].lap; });
    auto reference = silhouette(index);
    if (!cv::countNonZero(reference))
        return;
    for (int k : inc)
        if (k != index) {
            report(obs, 8, QStringLiteral("匹配空间站完整轮廓"));
            auto moving = silhouette(k);
            if (!cv::countNonZero(moving))
                continue;
            auto shift = fineShift(reference, moving, 12);
            if (cv::norm(shift) <= std::min(moving.rows, moving.cols) / 3.)
                align.shifts[k] += shift;
        }
}
void refineTransit(const Sequence &ds, std::string pattern, const std::vector<int> &inc, Alignment &align,
                   const Progress &obs) {
    std::vector<cv::Mat> cached(ds.frames.size());
    cv::Mat reference = cv::Mat::zeros(ds.frames[0].raw.size(), CV_64F);
    auto make = [&](int k) {
        return features(ds.frames[k], align.shifts[k], pattern, ds.rawMax, 1.3, 9.0);
    };
    for (int j : uniform(inc.size(), 16)) {
        const int k = inc[j];
        cached[k] = make(k);
        reference += cached[k];
    }
    double norm = cv::norm(reference);
    if (norm < 1.e-12)
        return;
    reference /= norm;
    std::vector<int> accepted;
    std::vector<double> xs, ys;
    for (int k : inc) {
        report(obs, 79, QStringLiteral("精修空间站共有结构"));
        auto moving = cached[k].empty() ? make(k) : std::move(cached[k]);
        if (reference.dot(moving) < .65)
            continue;
        Point correction = fineShift(reference, moving, 48);
        if (cv::norm(correction) <= 2) {
            accepted.push_back(k);
            xs.push_back(correction.x);
            ys.push_back(correction.y);
        }
    }
    if (accepted.size() < 3)
        return;
    Point med(percentile(xs, .5), percentile(ys, .5));
    auto candidate = align.shifts;
    for (size_t i = 0; i < accepted.size(); i++)
        candidate[accepted[i]] += Point(xs[i], ys[i]) - med;
    const double initial = coherence(ds, inc, pattern, align.shifts, obs);
    double score = coherence(ds, inc, pattern, candidate, obs);
    if ((1 - score * score) / std::max(1 - initial * initial, 1.e-9) <= .85 && score - initial >= .004)
        align.shifts = std::move(candidate);
}
std::vector<double> transitScores(const Sequence &ds, std::string pattern, const Alignment &a,
                                  const cv::Mat &model, const Progress &obs) {
    cv::Size size = ds.frames[0].raw.size();
    cv::Mat reduced(size, CV_64F);
    for (int y = 0; y < size.height; y++)
        for (int x = 0; x < size.width; x++)
            reduced.at<double>(y, x) = bilinear(model, 2. * x - size.width + model.cols * .5,
                                                2. * y - size.height + model.rows * .5);
    cv::Mat ref = filter(reduced, 2.0);
    double peak = maximum(ref);
    cv::Mat subject = ref > std::max(.12 * peak, .004 * ds.rawMax), sky = ref < .02 * peak;
    int minSamples = std::max(16, int(.65 * cv::countNonZero(subject)));
    sky.rowRange(0, std::min(8, sky.rows)).setTo(0);
    sky.rowRange(std::max(0, sky.rows - 8), sky.rows).setTo(0);
    sky.colRange(0, std::min(8, sky.cols)).setTo(0);
    sky.colRange(std::max(0, sky.cols - 8), sky.cols).setTo(0);
    std::vector<double> out(ds.frames.size());
    for (size_t k = 0; k < out.size(); k++) {
        if (!ds.frames[k].included)
            continue;
        report(obs, 86, QStringLiteral("测量空间站边缘细节"));
        auto &f = ds.frames[k];
        Point center = a.shifts[k] - f.origin;
        cv::Mat obj, dark;
        if (!f.mask.empty()) {
            cv::Mat valid;
            // The shared mask's other sensor pixels lie outside this crop.
            cv::erode(f.mask, valid, cv::getStructuringElement(cv::MORPH_RECT, {7, 7}),
                      {-1, -1}, 1, cv::BORDER_CONSTANT | cv::BORDER_ISOLATED);
            auto usable = centered(valid, center) > 252.45;
            obj = subject & usable;
            dark = sky & usable;
        } else {
            obj = subject;
            dark = sky;
        }
        if (cv::countNonZero(obj) < minSamples)
            continue;
        auto aligned = centered(target(f, pattern), center);
        auto fine = filter(aligned, .75, 1.5), broad = filter(aligned, 3, 6);
        auto skyValues = values(fine, dark);
        double noise = 0;
        if (skyValues.size() >= 32) {
            double med = percentile(skyValues, .5);
            for (double &d : skyValues)
                d = std::abs(d - med);
            noise = percentile(std::move(skyValues), .5) / .67449;
        }
        double f2 = std::max(0., cv::mean(fine.mul(fine), obj)[0] - noise * noise);
        double b2 = std::max(1.e-12, cv::mean(broad.mul(broad), obj)[0]);
        out[k] = std::sqrt(f2 / b2);
    }
    return out;
}
} // namespace astro::compact
