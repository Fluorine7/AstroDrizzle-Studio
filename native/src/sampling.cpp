#include "math.hpp"
#include "lunar_registration.hpp"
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

// AP fits measure displacement in the input frame relative to the reference.
// The projected correction rotates in the opposite direction. Remove only the
// displacement already tracked by fitLocal, with its original zero-mean convention.
void trackedRotation(std::vector<Point> &motion, const AP &ap, const Alignment &alignment,
                     Point cropCenter, const std::vector<Point> &relative) {
    motion.assign(relative.size(), Point{});
    auto add = [&](const AP &source, double weight) {
        if (source.fittedFrames.size() < 2)
            return;
        const Point offset = source.center - cropCenter;
        Point mean;
        for (int k : source.fittedFrames)
            mean += relative[k];
        mean /= double(source.fittedFrames.size());
        // The fitted subset can differ between APs and does not change when
        // frames are subsequently excluded or the keep fraction is adjusted.
        for (int k : source.fittedFrames) {
            const Point r = relative[k] - mean;
            motion[k] += weight * Point(r.x * offset.x - r.y * offset.y,
                                        r.y * offset.x + r.x * offset.y);
        }
    };
    add(ap, 1.);
    for (auto [index, weight] : ap.neighbors)
        add(alignment.aps.at(index), weight);
}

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
                         int count, int required) {
    const double cutoff = candidates[ranked[count - 1]].score;
    const double minimum = std::isfinite(cutoff) ? cutoff - .10 * std::abs(cutoff) : cutoff;
    std::array<bool, 64> seenRed{}, seenBlue{};
    std::vector<bool> used(candidates.size());
    std::vector<int> chosen;
    auto add = [&](int i) {
        chosen.push_back(i);
        seenRed[candidates[i].cells[0]] = seenBlue[candidates[i].cells[1]] = true;
        used[i] = true;
    };
    // When filling a shortfall, count the phases already supplied by good local fits.
    for (int i = 0; i < required; ++i)
        add(ranked[i]);
    while (int(chosen.size()) < count) {
        int bestGain = 0, best = -1;
        for (auto it = ranked.begin() + required; it != ranked.end(); ++it) {
            int i = *it;
            const auto &item = candidates[i];
            if (item.score < minimum)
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
        add(best);
    }
    for (int i : ranked) {
        if (int(chosen.size()) == count)
            break;
        if (!used[i])
            chosen.push_back(i);
    }
    return chosen;
}

std::vector<int> choose(const std::vector<Candidate> &candidates, bool bayer,
                        double fraction, const std::vector<unsigned char> &fitted) {
    int n = int(candidates.size());
    if (n == 0)
        return {};
    const int keep = retainedFrameCount(n, fraction);
    std::vector<int> order(n);
    std::iota(order.begin(), order.end(), 0);
    // Every AP needs the requested integration depth, including featureless sky.
    if (keep == n)
        return order;
    // Visibility alone does not imply a usable local registration. Only use
    // global-only shifts if there are too few accepted fits for this AP.
    int required = 0;
    if (!fitted.empty()) {
        const auto end = std::stable_partition(order.begin(), order.end(), [&](int i) {
            return fitted[candidates[i].window.frame] != 0;
        });
        const int good = int(end - order.begin());
        if (good >= keep)
            order.resize(good);
        else
            required = good;
    }
    if (int(order.size()) == keep)
        return order; // Stable partition preserved the original frame order.
    std::stable_sort(order.begin() + required, order.end(),
                     [&](int i, int j) { return candidates[i].score > candidates[j].score; });
    if (bayer && keep > 1)
        order = diverse(candidates, order, keep, required);
    else
        order.resize(keep);
    std::sort(order.begin(), order.end());
    return order;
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
    const double mid = rotationMidpoint(seq);
    bool rotated = false;
    for (const auto &frame : seq.frames) {
        result.angles.push_back(settings.correctionDegrees(frame.seconds, mid));
        rotated |= frame.included && std::abs(result.angles.back()) > 1e-4;
    }
    if (!rotated)
        std::fill(result.angles.begin(), result.angles.end(), 0.);
    std::vector<double> cosine(n), sine(n);
    std::vector<Point> relative, motion;
    if (rotated && settings.rotationRate != 0 && alignment.lunarRotation.empty())
        relative.resize(n);
    for (int k = 0; k < n; k++) {
        cosine[k] = std::cos(result.angles[k] * (pi / 180));
        sine[k] = std::sin(result.angles[k] * (pi / 180));
        if (!relative.empty()) {
            const double delta = (result.angles.at(alignment.reference) - result.angles[k]) * (pi / 180);
            relative[k] = {std::cos(delta) - 1., std::sin(delta)};
        }
    }
    result.patches.reserve(alignment.aps.size());
    std::vector<unsigned char> fitted;
    auto lastReport = std::chrono::steady_clock::now();
    for (const auto &ap : alignment.aps) {
        if (progress && std::chrono::steady_clock::now() - lastReport > std::chrono::milliseconds(200)) {
            report(progress, int(100 * result.patches.size() / alignment.aps.size()),
                   QStringLiteral("月面 AP 选帧"));
            lastReport = std::chrono::steady_clock::now();
        }
        Patch patch{ap.center - cropCenter, {}};
        if (!relative.empty())
            trackedRotation(motion, ap, alignment, cropCenter, relative);
        std::vector<Candidate> candidates;
        for (int k = 0; k < n; ++k) {
            if (!seq.frames[k].included || !ap.valid.at(k))
                continue;
            Point global = alignment.shifts.at(k) - seq.frames[k].origin - cropCenter;
            const Point measured = ap.center + global + ap.shifts.at(k);
            // Follow the observed terrain for the raw crop. The splat rotates
            // the samples itself, so its anchor must contain only residual motion.
            Point observed = measured;
            if (!alignment.lunarRotation.empty())
                observed += lunar::displacement(alignment.lunarRotation.at(k), patch.offset);
            cv::Point origin(evenRound(observed.x - result.side / 2), evenRound(observed.y - result.side / 2));
            if (origin.x >= size.width || origin.y >= size.height || origin.x + result.side <= 0 ||
                origin.y + result.side <= 0)
                continue;
            const Point center = motion.empty() ? measured : measured - motion[k];
            const double score = ap.scores.at(k);
            Candidate item{{k, center, origin, 1},
                           std::isfinite(score) ? score : -std::numeric_limits<double>::infinity(),
                           {}};
            if (bayer && fraction < 1.)
                for (int i = 0; i < 2; ++i) {
                    int c = 2 * i;
                    item.cells[i] = phaseCell(cfa[3 * i], patch.offset, center, result.colorOffset[c][k],
                                              result.colorScale[c], cosine[k], sine[k], bins);
                }
            candidates.push_back(item);
        }
        fitted.clear();
        if (fraction < 1. && ap.textured && !ap.fittedFrames.empty() && ap.fittedFrames.size() < seq.frames.size()) {
            fitted.assign(n, 0);
            for (int k : ap.fittedFrames)
                fitted.at(k) = 1;
        }
        auto selected = choose(candidates, bayer, fraction, fitted);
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
