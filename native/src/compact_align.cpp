#include "compact_internal.hpp"

namespace astro {
using namespace compact;
namespace {
struct Sensor {
    cv::Mat observation;
    cv::Mat mask;
    Point origin;
};
using Planes = std::vector<cv::Mat>;
Planes zeros(int count, int side) {
    Planes out(count);
    for (auto &plane : out)
        plane = cv::Mat::zeros(side, side, CV_64F);
    return out;
}
std::vector<int> subsample(const std::vector<int> &valid, int limit) {
    std::vector<int> result;
    for (int i : uniform(valid.size(), limit))
        result.push_back(valid[i]);
    return result;
}
struct Tap {
    int start = 0, count = 0;
    std::array<double, 4> w{};
};
std::vector<Tap> squareDrops(double center, int count, int side, double half) {
    std::vector<Tap> taps(count);
    for (int i = 0; i < count; i++) {
        double p = (i - center) * 2. + side * .5;
        auto &t = taps[i];
        t.start = std::max(0, int(std::ceil(p - half - .5)));
        int end = std::min(side - 1, int(std::floor(p + half + .5)));
        t.count = std::max(0, end - t.start + 1);
        for (int j = 0; j < t.count; j++) {
            double x = t.start + j;
            t.w[j] = std::max(0., std::min(p + half, x + .5) - std::max(p - half, x - .5));
        }
    }
    return taps;
}
Planes modelOf(const std::vector<Sensor> &observations, const Alignment &align,
               const std::vector<int> &selected, const std::array<int, 4> &ids, int channels, int side,
               double half, const Progress &observer, int pct) {
    Planes num = zeros(channels, side), den = zeros(channels, side);
    for (size_t j = 0; j < selected.size(); j++) {
        if (j % 25 == 0)
            report(observer, pct, QStringLiteral("构建二倍采样参考模型"));
        int k = selected[j];
        auto &f = observations[k];
        Point center = align.shifts[k] - f.origin;
        auto tx = squareDrops(center.x, f.observation.cols, side, half);
        auto ty = squareDrops(center.y, f.observation.rows, side, half);
        for (int y = 0; y < f.observation.rows; y++) {
            auto src = f.observation.ptr<double>(y);
            for (int x = 0; x < f.observation.cols; x++) {
                if (!f.mask.empty() && !f.mask.at<uchar>(y, x))
                    continue;
                int c = channel(ids[(y % 2) * 2 + x % 2]);
                double adu = src[x] / std::max(.001, align.alphas[k]);
                auto &xt = tx[x];
                auto &yt = ty[y];
                for (int v = 0; v < yt.count; v++) {
                    auto sums = num[c].ptr<double>(yt.start + v),
                         weights = den[c].ptr<double>(yt.start + v);
                    for (int u = 0; u < xt.count; u++) {
                        double w = yt.w[v] * xt.w[u];
                        sums[xt.start + u] += adu * w;
                        weights[xt.start + u] += w;
                    }
                }
            }
        }
    }
    for (int c = 0; c < channels; c++) {
        cv::divide(num[c], den[c], num[c]);
        num[c].setTo(0, den[c] <= 1.e-12);
    }
    return num;
}
cv::Rect alignBox(int side, bool planet) {
    if (planet && side >= 96) {
        int span = std::min({side - 8, 192, std::max(56, side / 4 * 2)});
        int offset = (side - span) / 4 * 2;
        return {offset, offset, span, span};
    }
    int pad = std::min(4, (side - 2) / 4 * 2);
    return {pad, pad, side - 2 * pad, side - 2 * pad};
}
struct Piece {
    Point d;
    double brightness;
};
Piece fit(const Sensor &f, Point center, double alpha, const Planes &model, const Planes &gx,
          const Planes &gy, cv::Rect box, const std::array<int, 4> &ids, double rawMax) {
    cv::Matx33d normal = cv::Matx33d::eye() * 1.e-6;
    cv::Vec3d rhs(0, 0, 0);
    double o = model[0].rows * .5;
    for (int y = box.y; y < box.br().y; y++) {
        double sy = 2 * (y - center.y) + o;
        for (int x = box.x; x < box.br().x; x++) {
            if (!f.mask.empty() && !f.mask.at<uchar>(y, x))
                continue;
            double sx = 2 * (x - center.x) + o;
            int c = channel(ids[(y % 2) * 2 + x % 2]);
            double pred = bilinear(model[c], sx, sy);
            double residual = f.observation.at<double>(y, x) - alpha * pred;
            double cutoff = 2 * std::max(.05 * rawMax, .28 * std::abs(pred));
            double weight = std::abs(residual) > cutoff ? cutoff / std::max(1.e-9, std::abs(residual)) : 1.;
            cv::Vec3d jac(-2 * alpha * bilinear(gx[c], sx, sy), -2 * alpha * bilinear(gy[c], sx, sy), pred);
            for (int i = 0; i < 3; i++) {
                rhs[i] += weight * jac[i] * residual;
                for (int j = i; j < 3; j++)
                    normal(i, j) += weight * jac[i] * jac[j];
            }
        }
    }
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < i; j++)
            normal(i, j) = normal(j, i);
    auto delta = normal.solve(rhs);
    return {{std::clamp(delta(0), -.8, .8), std::clamp(delta(1), -.8, .8)}, std::clamp(delta(2), -.2, .2)};
}
std::vector<double> robustZ(const std::vector<double> &scores, const std::vector<int> &indices) {
    std::vector<double> sub;
    for (auto i : indices)
        sub.push_back(scores[i]);
    double median = percentile(sub, .5), iqr = percentile(sub, .75) - percentile(sub, .25);
    if (iqr <= 1.e-9) {
        cv::Scalar mean, sd;
        cv::meanStdDev(sub, mean, sd);
        iqr = std::max(1.e-9, sd[0]);
    }
    std::vector<double> result;
    for (double v : scores)
        result.push_back((v - median) / iqr);
    return result;
}
} // namespace
Alignment alignCompact(const Sequence &full, const Settings &s, const Progress &observer) {
    if (full.frames.empty())
        throw std::invalid_argument("没有提取帧");
    Sequence data = full;
    const auto initial = data.frames[0].raw.size();
    if (initial.width != initial.height || initial.width > 256) {
        int span = std::min({224, initial.width / 2 * 2, initial.height / 2 * 2});
        for (auto &f : data.frames) {
            Point center = f.centroid - f.origin;
            cv::Point a(std::clamp(evenRound(center.x - span * .5), 0, (initial.width - span) / 2 * 2),
                        std::clamp(evenRound(center.y - span * .5), 0, (initial.height - span) / 2 * 2));
            cv::Rect roi(a, cv::Size(span, span));
            f.raw = f.raw(roi);
            f.origin += Point(a);
            if (!f.mask.empty())
                f.mask = f.mask(roi);
        }
    }
    std::vector<int> included;
    std::vector<double> flux, lap;
    Alignment result;
    std::string pattern = data.frames[0].raw.channels() == 3 ? "" : s.pattern;
    auto ids = siteIds(pattern);
    std::vector<Sensor> observations(data.frames.size());
    for (int k = 0; k < int(data.frames.size()); k++) {
        auto &f = data.frames[k];
        result.shifts.push_back(f.centroid);
        lap.push_back(f.lap);
        if (!f.included)
            continue;
        included.push_back(k);
        flux.push_back(f.flux);
        cv::Mat source;
        trackingPlane(f.raw).convertTo(source, CV_64F);
        for (int y = 0; y < source.rows; y++)
            for (int x = 0; x < source.cols; x++)
                source.at<double>(y, x) -= f.background[ids[(y % 2) * 2 + x % 2]];
        observations[k] = {source, f.mask, f.origin};
    }
    if (included.empty())
        throw std::invalid_argument("没有有效帧可供配准");
    const double medianFlux = std::max(percentile(flux, .5), std::min(1., data.rawMax / 255.));
    for (auto &f : data.frames)
        result.alphas.push_back(std::clamp(f.flux / medianFlux, .25, 3.));
    int nCh = pattern.empty() ? 1 : 3;
    bool planet = s.mode == Mode::Planet;
    cv::Rect box = alignBox(data.frames[0].raw.rows, planet);
    int boxEstimate = planet && data.frames[0].raw.rows >= 96 ? box.width : data.frames[0].raw.cols;
    int modelSide = std::clamp((boxEstimate * 2 + 32) / 16 * 16, 160, 512);
    const double threshold = std::max(.015 * data.rawMax, 4 * std::min(1., data.rawMax / 255.));
    auto small = subsample(included, 700), large = subsample(included, 1500);
    if (!planet)
        seedTransit(data, pattern, included, result, observer);
    for (int pass = 0; pass < 6; pass++) {
        auto before = result.shifts;
        auto model = modelOf(observations, result, pass < 2 ? small : large, ids, nCh, modelSide,
                             pass < 2   ? .85
                             : pass < 4 ? .72
                                        : .65,
                             observer, 10 + 10 * pass);
        Planes gx, gy;
        for (auto &plane : model) {
            gx.push_back(gradient(plane, true));
            gy.push_back(gradient(plane, false));
        }
        double maxMove = 0;
        // Each exposure reads the same frozen model. Keep the convergence
        // reduction and the cancellable observer on the calling thread.
        std::vector<double> steps(included.size());
        for (size_t start = 0; start < included.size(); start += 500) {
            size_t end = std::min(included.size(), start + 500);
            for (int iter = 0; iter < 3; iter++) {
                report(observer, 10 + pass * 10, QStringLiteral("原始像素迭代配准"));
                cv::parallel_for_(cv::Range(int(start), int(end)), [&](const cv::Range &range) {
                    for (int j = range.start; j < range.end; ++j) {
                        int k = included[j];
                        const auto &f = observations[k];
                        auto step = fit(f, result.shifts[k] - f.origin, result.alphas[k], model, gx, gy, box,
                                        ids, data.rawMax);
                        result.shifts[k] += step.d;
                        result.alphas[k] = std::clamp(result.alphas[k] + step.brightness, .25, 3.);
                        steps[j] = std::max(std::abs(step.d.x), std::abs(step.d.y));
                    }
                });
                if (*std::max_element(steps.begin() + start, steps.begin() + end) < .001)
                    break;
            }
        }
        cv::Mat lum = model[0].clone();
        for (int c = 1; c < nCh; c++)
            lum += model[c];
        lum /= double(nCh);
        lum.setTo(0, lum <= threshold);
        double mass = 0;
        Point weighted;
        for (int y = 0; y < modelSide; y++)
            for (int x = 0; x < modelSide; x++) {
                double p = lum.at<double>(y, x);
                mass += p;
                weighted += Point(x * p, y * p);
            }
        Point correction =
            mass > 0 ? (weighted / mass - Point(modelSide * .5, modelSide * .5)) * .5 : Point{};
        std::vector<double> alpha;
        for (int k : included) {
            auto change = result.shifts[k] - before[k];
            maxMove = std::max({maxMove, std::abs(change.x), std::abs(change.y)});
            result.shifts[k] += correction;
            alpha.push_back(result.alphas[k]);
        }
        double med = std::max(.001, percentile(std::move(alpha), .5));
        for (double &a : result.alphas)
            a /= med;
        if (pass >= 3 && maxMove < .008)
            break;
    }
    if (!planet && included.size() >= 3)
        refineTransit(data, pattern, included, result, observer);
    auto model = modelOf(observations, result, large, ids, nCh, modelSide, .70, observer, 80);
    Planes hp;
    for (auto &plane : model) {
        cv::Mat blur;
        cv::GaussianBlur(plane, blur, {15, 15}, 2.2, 2.2, cv::BORDER_REPLICATE);
        hp.push_back(plane - blur);
    }
    std::vector<double> sharp(observations.size()), errors(observations.size());
    auto scoreFrame = [&](int k) {
        const auto &f = observations[k];
        Point center = result.shifts[k] - f.origin;
        double alpha = std::max(.001, result.alphas[k]), sum = 0, hpPower = 1.e-12, se = 0, power = 1.e-12;
        for (int y = box.y; y < box.br().y; y++)
            for (int x = box.x; x < box.br().x; x++) {
                if (!f.mask.empty() && !f.mask.at<uchar>(y, x))
                    continue;
                double sx = (x - center.x) * 2 + modelSide * .5, sy = (y - center.y) * 2 + modelSide * .5;
                int c = channel(ids[(y % 2) * 2 + x % 2]);
                double adu = f.observation.at<double>(y, x) / alpha, pred = bilinear(model[c], sx, sy),
                       high = bilinear(hp[c], sx, sy);
                sum += adu * high;
                hpPower += high * high;
                if (pred > threshold) {
                    se += (adu - pred) * (adu - pred);
                    power += pred * pred;
                }
            }
        sharp[k] = sum / hpPower;
        errors[k] = std::sqrt(se / power);
    };
    for (int start = 0; start < int(included.size()); start += 256) {
        report(observer, 84, QStringLiteral("测量清晰度与配准残差"));
        cv::parallel_for_(cv::Range(start, std::min(start + 256, int(included.size()))),
                          [&](const cv::Range &range) {
                              for (int j = range.start; j < range.end; ++j)
                                  scoreFrame(included[j]);
                          });
    }
    sharp = robustZ(sharp, included);
    errors = robustZ(errors, included);
    lap = robustZ(lap, included);
    result.scores.resize(data.frames.size());
    for (int i : included)
        result.scores[i] = .6 * sharp[i] + .4 * lap[i] - .35 * errors[i];
    if (!planet && included.size() >= 3) {
        auto detail = transitScores(data, pattern, result, model[nCh == 3 ? 1 : 0], observer);
        int nz = 0;
        for (int i : included)
            nz += detail[i] != 0;
        if (nz >= 3) {
            auto score = robustZ(detail, included);
            for (int i : included)
                result.scores[i] = .80 * score[i] - .20 * errors[i];
        }
    }
    if (nCh == 3) {
        int left = modelSide / 2 - 56;
        cv::Rect roi(left, left, 112, 112);
        for (int c : {0, 2}) {
            Point shift = fineShift(model[1](roi), model[c](roi), 50);
            result.colorOffset[c] = Point(std::clamp(shift.x, -4., 4.), std::clamp(shift.y, -4., 4.)) * .5;
        }
    }
    result.reference = *std::max_element(included.begin(), included.end(),
                                         [&](int a, int b) { return result.scores[a] < result.scores[b]; });
    report(observer, 100, QStringLiteral("配准与质量分析完成"));
    return result;
}
} // namespace astro
