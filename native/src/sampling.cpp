#include "math.hpp"
#include "splat.hpp"
#include <chrono>
#include <limits>

namespace astro {
namespace {

struct Candidate {
    Window window;
    double score;
    std::array<int, 2> cells;
};

double mod2(double value) { return value - 2 * std::floor(value / 2); }

int phaseCell(Point site, Point apOffset, Point center, Point translation, double scale, double cosine,
              double sine, int bins) {
    Point inverse{cosine * apOffset.x + sine * apOffset.y - apOffset.x,
                  -sine * apOffset.x + cosine * apOffset.y - apOffset.y};
    Point raw = (center + inverse) * scale + translation;
    double dx = mod2(site.x - raw.x + 1) - 1, dy = mod2(site.y - raw.y + 1) - 1;
    auto cell = [bins](double x) { return int(std::floor(mod2(x) * (.5 * bins) + .5)) % bins; };
    return cell(cosine * dx - sine * dy) + bins * cell(sine * dx + cosine * dy);
}

// Preserve sharpness order for ties; a frame contributes at most two new phase cells.
std::vector<int> diverse(const std::vector<Candidate> &candidates, const std::vector<int> &ranked,
                         int count, bool equalScores) {
    const double cutoff = candidates[ranked[count - 1]].score;
    const double minimum = std::isfinite(cutoff) ? cutoff - .10 * std::abs(cutoff) : cutoff;
    std::array<bool, 64> seenRed{}, seenBlue{};
    std::vector<bool> used(candidates.size());
    std::vector<int> chosen;
    while (int(chosen.size()) < count) {
        int bestGain = 0, best = -1;
        for (int i : ranked) {
            const auto &item = candidates[i];
            if (!equalScores && item.score < minimum)
                break;
            int gain = int(!seenRed[item.cells[0]]) + int(!seenBlue[item.cells[1]]);
            if (gain > bestGain) {
                best = i;
                bestGain = gain;
                if (gain == 2)
                    break;
            }
        }
        if (best < 0)
            break;
        chosen.push_back(best);
        seenRed[candidates[best].cells[0]] = seenBlue[candidates[best].cells[1]] = true;
        used[best] = true;
    }
    for (int i : ranked) {
        if (int(chosen.size()) == count)
            break;
        if (!used[i])
            chosen.push_back(i);
    }
    return chosen;
}

std::vector<int> choose(const std::vector<Candidate> &candidates, bool sky, bool bayer, bool touchesEdge,
                        double fraction, double scale) {
    int n = int(candidates.size());
    if (n == 0)
        return {};
    int keep = std::clamp(int(std::nearbyint(n * fraction)), 1, n);
    std::vector<int> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::vector<int> chosen;
    if (sky && !touchesEdge) {
        int nSky = std::min(keep, std::max(4, int(std::nearbyint(3 * scale))));
        for (int i = 0; i < nSky; i++)
            chosen.push_back(i == nSky - 1 && nSky > 1 ? n - 1
                                                       : int(i * (double(n - 1) / std::max(1, nSky - 1))));
        if (bayer && nSky < keep) {
            std::vector<bool> added(n);
            for (int i : chosen)
                added[i] = true;
            auto append = [&](int i) {
                if (!added[i] && int(chosen.size()) < keep) {
                    chosen.push_back(i);
                    added[i] = true;
                }
            };
            for (bool maximum : {false, true}) {
                for (bool x : {true, false}) {
                    auto coord = [&](int i) {
                        return x ? candidates[i].window.center.x : candidates[i].window.center.y;
                    };
                    int best = 0;
                    for (int i = 1; i < n; i++) {
                        if (maximum ? coord(i) > coord(best) : coord(i) < coord(best))
                            best = i;
                    }
                    append(best);
                }
            }
            for (int i : diverse(candidates, order, nSky, true))
                append(i);
        }
    } else if (keep < n) {
        std::stable_sort(order.begin(), order.end(),
                         [&](int i, int j) { return candidates[i].score > candidates[j].score; });
        if (bayer && keep > 1)
            chosen = diverse(candidates, order, keep, false);
        else
            chosen.assign(order.begin(), order.begin() + keep);
    } else {
        return order;
    }
    std::sort(chosen.begin(), chosen.end());
    return chosen;
}

} // namespace

Sampling selectLunar(const Sequence &seq, const Alignment &alignment, const Settings &settings,
                     const Progress &progress) {
    if (seq.frames.empty() || alignment.aps.empty() || alignment.apSize < 1)
        throw std::invalid_argument("需要月面 AP 配准结果");
    const int n = int(seq.frames.size());
    const cv::Size size = seq.frames.front().raw.size();
    const Point cropCenter{size.width * .5, size.height * .5};
    const Point sensorCenter{seq.sensor.width * .5, seq.sensor.height * .5};
    const bool bayer = !settings.pattern.empty() && seq.frames.front().raw.channels() == 1;
    const auto cfa = bayer ? sites(settings.pattern) : std::array<cv::Point, 4>{};
    int bins = std::clamp(2 * int(std::ceil(settings.scale)), 2, 8);
    double fraction = std::clamp(settings.keep, .01, 1.);
    Sampling result;
    result.side = alignment.apSize;
    if (bayer && settings.correctColor)
        result.colorScale = alignment.colorScale;
    for (int c = 0; c < 3; ++c) {
        auto &offsets = result.colorOffset[c];
        offsets.resize(n);
        if (bayer && settings.correctColor && c != 1)
            for (int k = 0; k < n; k++)
                offsets[k] = alignment.colorOffset[c] +
                             (seq.frames[k].origin - sensorCenter) * (result.colorScale[c] - 1);
    }
    double lo = std::numeric_limits<double>::infinity(), hi = -lo;
    for (const auto &frame : seq.frames)
        if (frame.included) {
            lo = std::min(lo, frame.seconds);
            hi = std::max(hi, frame.seconds);
        }
    if (!std::isfinite(lo))
        throw std::invalid_argument("没有有效帧");
    const double mid = (lo + hi) * .5;
    bool rotated = false;
    for (const auto &frame : seq.frames) {
        result.angles.push_back(settings.epochOffset -
                                (settings.rotationRate / 60.) * (frame.seconds - mid));
        rotated |= frame.included && std::abs(result.angles.back()) > 1e-4;
    }
    if (!rotated)
        std::fill(result.angles.begin(), result.angles.end(), 0.);
    std::vector<double> cosine(n), sine(n);
    for (int k = 0; k < n; k++) {
        cosine[k] = std::cos(result.angles[k] * (pi / 180));
        sine[k] = std::sin(result.angles[k] * (pi / 180));
    }
    result.patches.reserve(alignment.aps.size());
    auto lastReport = std::chrono::steady_clock::now();
    for (const auto &ap : alignment.aps) {
        if (progress && std::chrono::steady_clock::now() - lastReport > std::chrono::milliseconds(200)) {
            report(progress, int(100 * result.patches.size() / alignment.aps.size()),
                   QStringLiteral("月面 AP 选帧"));
            lastReport = std::chrono::steady_clock::now();
        }
        Patch patch{ap.center - cropCenter, {}};
        std::vector<Candidate> candidates;
        bool touchesEdge = false;
        for (int k = 0; k < n; ++k) {
            if (!seq.frames[k].included || !ap.valid.at(k))
                continue;
            Point global = alignment.shifts.at(k) - seq.frames[k].origin - cropCenter;
            Point center = ap.center + global + ap.shifts.at(k);
            cv::Point origin(evenRound(center.x - result.side / 2), evenRound(center.y - result.side / 2));
            if (origin.x >= size.width || origin.y >= size.height || origin.x + result.side <= 0 ||
                origin.y + result.side <= 0)
                continue;
            touchesEdge |=
                bayer && (origin.x <= 0 || origin.y <= 0 || origin.x + result.side >= size.width ||
                          origin.y + result.side >= size.height);
            const double score = ap.scores.at(k);
            Candidate item{{k, center, origin, 1},
                           std::isfinite(score) ? score : -std::numeric_limits<double>::infinity(),
                           {}};
            if (bayer)
                for (int i = 0; i < 2; ++i) {
                    int c = 2 * i;
                    item.cells[i] = phaseCell(cfa[3 * i], patch.offset, center, result.colorOffset[c][k],
                                              result.colorScale[c], cosine[k], sine[k], bins);
                }
            candidates.push_back(item);
        }
        std::vector<int> selected =
            choose(candidates, ap.sky, bayer, touchesEdge, fraction, settings.scale);
        std::vector<double> scores;
        for (int i : selected) {
            patch.windows.push_back(candidates[i].window);
            scores.push_back(candidates[i].score);
        }
        if (settings.qualityWeights && !scores.empty() &&
            std::all_of(scores.begin(), scores.end(), [](double x) { return std::isfinite(x); })) {
            double median = percentile(scores, .5);
            double iqr = std::max(percentile(scores, .75) - percentile(scores, .25), 1e-6);
            for (size_t j = 0; j < selected.size(); ++j)
                patch.windows[j].weight = std::clamp(1 + .35 * (scores[j] - median) / iqr, .4, 1.8);
        }
        result.patches.push_back(std::move(patch));
    }
    return result;
}
} // namespace astro
