#include "analysis.hpp"
#include "math.hpp"
#include <atomic>
#include <climits>
#include <limits>
#include <set>
#include <stdexcept>
#include <tuple>

namespace astro {
namespace {
using Values = std::vector<double>;
bool isBayer(const Sequence &seq, const Settings &s) {
    return !s.pattern.empty() && !seq.frames.empty() && seq.frames[0].raw.channels() == 1;
}
double mod(double v, double p) { return v - std::floor(v / p) * p; }
double periodic(double v, double p) { return mod(v + p * .5, p) - p * .5; }
Point rotate(Point p, double c, double s) { return {c * p.x - s * p.y, s * p.x + c * p.y}; }
Point low(Point a, Point b) { return {std::min(a.x, b.x), std::min(a.y, b.y)}; }
Point high(Point a, Point b) { return {std::max(a.x, b.x), std::max(a.y, b.y)}; }
int iround(double x) { return int(std::nearbyint(x)); }
Values candidates(const Settings &s, bool bayer) {
    bool gaussian = s.kernel == "gaussian";
    Values out = gaussian ? Values{.30, .35, .40, .45, .50, .55, .60, .70, .80, .95}
                          : Values{.55, .60, .65, .70, .75, .80, .85, .90, .95, 1, 1.15};
    double floor = gaussian ? (bayer && s.scale >= 1.8 ? .35 : .30) : (bayer && s.scale >= 1.8 ? .6 : .55);
    if (s.scale >= 2.5)
        floor = std::max(floor, gaussian ? (bayer ? .4 : .35) : .75);
    out.erase(out.begin(), std::lower_bound(out.begin(), out.end(), floor));
    return out;
}
double kernel1d(double delta, double period, double param, double halfPixel, bool gaussian) {
    double support = gaussian ? 2.5 * param : .5 * param + halfPixel;
    int wraps = int(std::ceil((support + period * .5) / period));
    double out = 0;
    for (int i = -wraps; i <= wraps; i++) {
        double d = delta + i * period;
        if (gaussian) {
            if (std::abs(d) <= support)
                out += std::exp(-.5 * d * d / (param * param));
        } else
            out += std::max(0., std::min(param * .5, d + halfPixel) - std::max(-param * .5, d - halfPixel));
    }
    return out;
}
KernelAdvice compactAdvice(const Sequence &seq, const Alignment &al, const Settings &s,
                           const std::vector<int> &indices) {
    const int n = int(indices.size());
    bool bayer = isBayer(seq, s), gaussian = s.kernel == "gaussian",
         transit =
             s.mode == Mode::Transit && !s.qualityWeights && s.rotationRate == 0 && s.epochOffset == 0;
    if (!n)
        return {gaussian ? .45 : .90, 0, 1, QStringLiteral("无有效帧，使用默认参数")};
    int sub = std::min(n, 600);
    double pitch = bayer ? 2. : 1.;
    int grid = std::clamp(iround(pitch * s.scale * 2), 4, 16);
    double median = 0;
    if (s.qualityWeights) {
        Values q;
        for (int k : indices)
            q.push_back(al.scores.at(k));
        median = percentile(std::move(q), .5);
    }
    KernelAdvice out;
    for (double param : candidates(s, bayer)) {
        cv::Mat1d ox(grid, sub), oy(grid, sub);
        for (int j = 0; j < sub; j++) {
            int k = indices[sub <= 1 ? 0 : int(j * (n - 1.) / (sub - 1))];
            double fw = s.qualityWeights ? std::clamp(1 + .35 * (al.scores.at(k) - median), .4, 1.8) : 1.;
            for (int i = 0; i < grid; i++) {
                double pos = (i + .5) * pitch / grid;
                ox(i, j) = fw * kernel1d(periodic(pos - al.shifts.at(k).x, pitch), pitch, param,
                                         .5 / s.scale, gaussian);
                oy(i, j) = kernel1d(periodic(pos - al.shifts.at(k).y, pitch), pitch, param, .5 / s.scale,
                                    gaussian);
            }
        }
        double minEff = std::numeric_limits<double>::infinity(), maxShare = 0;
        cv::Mat1d weights = oy * ox.t();
        cv::Scalar mean, sd;
        cv::meanStdDev(weights, mean, sd);
        double minWeight;
        cv::minMaxLoc(weights, &minWeight);
        out = {
            param, mean[0] > 1e-12 ? sd[0] / mean[0] : 9.99, mean[0] > 1e-12 ? minWeight / mean[0] : 0, {}};
        if (!gaussian) {
            if (out.minRelative >= .20 && out.cv <= .21)
                break;
            continue;
        }
        for (int y = 0; y < grid; y++)
            for (int x = 0; x < grid; x++) {
                double maxW = 0, power = 0;
                for (int k = 0; k < sub; k++) {
                    double v = oy(y, k) * ox(x, k);
                    maxW = std::max(maxW, v);
                    power += v * v;
                }
                double sum = weights(y, x);
                maxShare = std::max(maxShare, maxW / std::max(sum, 1.e-18));
                minEff = std::min(minEff, power > 0 ? sum * sum / power : 0.);
            }
        bool sharp = transit && sub >= 12 && out.cv <= .20 && out.minRelative >= .60 && minEff >= 12;
        if (((out.minRelative >= .25 && out.cv <= .13) || sharp) &&
            (!bayer || maxShare <= std::max(.17, 1.35 / sub)))
            break;
    }
    out.reason = QStringLiteral("%1 帧，推荐核 %2，预计 CV %3")
                     .arg(n)
                     .arg(out.width, 0, 'f', 2)
                     .arg(out.cv, 0, 'f', 2);
    return out;
}

// sites() returns R, G1, G2, B. Either green lattice can cover a green pixel.
constexpr std::array<int, 4> channelForSite{0, 1, 1, 2};
struct Geometry {
    Point origin, interiorFirst, interiorLast;
    double co, si;
    int frame;
    std::array<Point, 4> first, last;
};
struct PatchInfo {
    std::vector<cv::Mat> spectra;
    size_t index = 0;
    double axisReach = 0;
    Point lower{INFINITY, INFINITY}, upper{-INFINITY, -INFINITY};
    bool sky;
};
// Worker stripes only poll the thread-safe flag. Report cancellation on the
// calling thread once all stripes have stopped, before consuming partial results.
struct AdviceCancellation {
    const Settings &settings;
    std::atomic<bool> stopped{false};
    bool poll() {
        if (stopped.load(std::memory_order_relaxed))
            return true;
        if (!settings.cancelled || !settings.cancelled())
            return false;
        stopped.store(true, std::memory_order_relaxed);
        return true;
    }
    void check() {
        if (poll())
            throw std::runtime_error("操作已取消");
    }
};
bool hasHoles(const PatchInfo &patch, const Sampling &plan, cv::Size crop, cv::Size out, const Settings &s,
              bool bayer, double param, const std::vector<Point> &angles, const Progress &progress,
              AdviceCancellation &cancel) {
    const int pitch = bayer ? 2 : 1;
    const bool square = s.kernel == "square";
    if (!square && 2.5 * param - 1.e-10 >= pitch * .5 * patch.axisReach)
        return false;
    const auto pattern = bayer ? sites(s.pattern) : std::array<cv::Point, 4>{};
    const Patch &selected = plan.patches[patch.index];
    // Exact lattice checks need geometry for the current AP only. The keep-fraction
    // search and the common wide Gaussian path never allocate these per-frame bounds.
    std::vector<Geometry> frames;
    frames.reserve(selected.windows.size());
    for (const Window &window : selected.windows) {
        if (frames.size() % 256 == 0 && cancel.poll())
            return false;
        Point first = high(Point(window.origin), {}),
              last =
                  low(Point(window.origin) + Point(plan.side, plan.side), Point(crop.width, crop.height)) -
                  Point(1, 1);
        Point dir = angles[window.frame];
        Geometry g{window.center - selected.offset,
                   {-INFINITY, -INFINITY},
                   {INFINITY, INFINITY},
                   dir.x,
                   dir.y,
                   window.frame,
                   {},
                   {}};
        for (int a = 0; a < (bayer ? 4 : 1); a++) {
            Point site = pattern[a];
            g.first[a] = first + Point(mod(site.x - first.x, pitch), mod(site.y - first.y, pitch));
            g.last[a] = last - Point(mod(last.x - site.x, pitch), mod(last.y - site.y, pitch));
            int c = channelForSite[a];
            if (a == 2)
                continue; // Both green sites share the same transform.
            Point shift = plan.colorOffset[c][window.frame];
            double factor = plan.colorScale[c];
            g.interiorFirst =
                high(g.interiorFirst, (first + Point(pitch * .5, pitch * .5) - shift) / factor);
            g.interiorLast = low(g.interiorLast, (last - Point(pitch * .5, pitch * .5) - shift) / factor);
        }
        frames.push_back(g);
    }
    const Point center(out.width * .5, out.height * .5);
    const Point lo = patch.lower * s.scale + center, hi = patch.upper * s.scale + center;
    const int x0 = std::max(0, int(std::floor(lo.x))), y0 = std::max(0, int(std::floor(lo.y)));
    const int x1 = std::min(out.width, int(std::ceil(hi.x)) + 1),
              y1 = std::min(out.height, int(std::ceil(hi.y)) + 1);
    // With translation alone, the CFA footprint repeats every pitch * scale
    // output columns. Only skip repeats inside the intersection of *all*
    // frames' valid interiors. At a cropped edge the available sites can change.
    int skipBegin = x1, skipEnd = x1;
    const double period = pitch * s.scale;
    if (square && period == std::floor(period) && plan.colorScale[0] == 1 &&
        plan.colorScale[2] == 1 && !frames.empty()) {
        double first = x0, last = x1 - 1.;
        for (const auto &g : frames) {
            if (g.co != 1. || g.si != 0.) {
                first = last;
                break;
            }
            first = std::max(first, center.x + s.scale * (g.interiorFirst.x - g.origin.x));
            last = std::min(last, center.x + s.scale * (g.interiorLast.x - g.origin.x));
        }
        if (last - first > period) {
            skipBegin = int(std::ceil(first) + period);
            skipEnd = int(std::floor(last)) + 1;
        }
    }
    for (int y = y0; y < y1; y++) {
        if (cancel.poll())
            return false;
        if ((y - y0) % 64 == 0)
            report(progress, 85, QStringLiteral("核验实际投影覆盖"));
        for (int x = x0; x < x1; x++) {
            if (x == skipBegin) {
                x = skipEnd;
                if (x >= x1)
                    break;
            }
            Point p = (Point(x, y) - center) / s.scale;
            bool seen = false, found[3]{false, !bayer, !bayer};
            for (const auto &g : frames) {
                Point q = rotate(p, g.co, -g.si) + g.origin;
                bool inside = q.x >= g.interiorFirst.x && q.x <= g.interiorLast.x &&
                              q.y >= g.interiorFirst.y && q.y <= g.interiorLast.y;
                seen |= inside;
                double extent = std::abs(g.co) + std::abs(g.si);
                if (!square && inside && 2.5 * param - 1e-10 >= pitch * .5 * extent) {
                    found[0] = found[1] = found[2] = true;
                    break;
                }
                for (int a = 0; a < (bayer ? 4 : 1); a++)
                    if (!found[channelForSite[a]]) {
                        int c = channelForSite[a];
                        Point site = pattern[a];
                        Point first = g.first[a], last = g.last[a];
                        if (first.x > last.x || first.y > last.y)
                            continue;
                        double factor = plan.colorScale[c], halfOut = .5 * factor / s.scale;
                        Point raw = q * factor + plan.colorOffset[c][g.frame];
                        Point left{pitch * std::floor((raw.x - site.x) / pitch) + site.x,
                                   pitch * std::floor((raw.y - site.y) / pitch) + site.y};
                        double projLimit =
                            square ? param * .5 * extent + halfOut - 1e-4 : 2.5 * param - 1.e-10;
                        double rawLimit = param * .5 + halfOut * extent - 1e-4;
                        for (int sy : {0, pitch})
                            for (int sx : {0, pitch}) {
                                Point delta = low(last, high(first, left + Point(sx, sy))) - raw;
                                Point rotated = rotate(delta, g.co, g.si);
                                found[c] |=
                                    std::abs(rotated.x) <= projLimit && std::abs(rotated.y) <= projLimit &&
                                    (!square ||
                                     (std::abs(delta.x) <= rawLimit && std::abs(delta.y) <= rawLimit));
                            }
                    }
                if (found[0] && found[1] && found[2])
                    break;
            }
            if (seen && !(found[0] && found[1] && found[2]))
                return true;
        }
    }
    return false;
}
KernelAdvice lunarAdvice(const Sequence &seq, const Alignment &al, const Settings &s, const Sampling &plan,
                         bool verify, const Progress &progress) {
    AdviceCancellation cancel{s};
    const int grid = 32;
    bool bayer = isBayer(seq, s), gaussian = s.kernel == "gaussian";
    const int pitch = bayer ? 2 : 1, colors = bayer ? 2 : 1;
    bool rotated = std::any_of(plan.angles.begin(), plan.angles.end(),
                               [](double angle) { return std::abs(angle) > 1e-4; });
    bool transformed = rotated || plan.colorScale[0] != 1 || plan.colorScale[2] != 1;
    const bool verifyCoverage = verify && (transformed || (bayer && !gaussian));
    auto widths = candidates(s, bayer);
    if (!gaussian && (transformed || bayer)) {
        widths.push_back(1.3);
        widths.push_back(1.5);
    }
    cv::Size crop = seq.frames.front().raw.size(), out = s.outputSize;
    if (out.empty())
        out = automaticOutputSize(crop, s.scale);
    const Point half(out.width / (2 * s.scale), out.height / (2 * s.scale));
    auto bsites = bayer ? sites(s.pattern) : std::array<cv::Point, 4>{};
    std::vector<Point> angles;
    angles.reserve(plan.angles.size());
    for (double angle : plan.angles)
        angles.emplace_back(std::cos(angle * pi / 180), std::sin(angle * pi / 180));
    std::vector<PatchInfo> patches;
    double drop = widths.back() / (*std::min_element(plan.colorScale.begin(), plan.colorScale.end()));
    double pad = gaussian ? 2.5 * drop : std::sqrt(2.) * drop * .5 + .5 / s.scale;
    for (size_t i = 0; i < plan.patches.size(); i++) {
        cancel.check();
        if (i % 16 == 0)
            report(progress, int(20 * i / plan.patches.size()), QStringLiteral("统计 AP 投影相位"));
        const auto &ap = plan.patches[i];
        if (ap.windows.empty())
            continue;
        PatchInfo info;
        info.sky = al.aps.at(i).sky;
        info.index = i;
        std::vector<cv::Mat1f> hist;
        for (int a = 0; a < colors; a++)
            hist.emplace_back(grid, grid, 0.f);
        bool reaches = false;
        for (auto &w : ap.windows) {
            double co = angles[w.frame].x, si = angles[w.frame].y;
            info.axisReach = std::max(info.axisReach, std::abs(co) + std::abs(si));
            Point f = high(Point(w.origin), {}),
                  l = low(Point(w.origin) + Point(plan.side, plan.side), Point(crop.width, crop.height)) -
                      Point(1, 1);
            for (int c = 0; c < (bayer ? 3 : 1); c++) {
                auto shift = plan.colorOffset[c][w.frame];
                double factor = plan.colorScale[c];
                Point middle = rotate(((f + l) * .5 - shift) / factor - (w.center - ap.offset), co, si);
                Point h = (l - f) * (.5 / factor);
                Point ext(std::abs(co) * h.x + std::abs(si) * h.y, std::abs(si) * h.x + std::abs(co) * h.y);
                Point pl = middle - ext, pu = middle + ext;
                info.lower = low(info.lower, pl);
                info.upper = high(info.upper, pu);
                reaches |= pl.x <= half.x + pad && pl.y <= half.y + pad && pu.x >= -half.x - pad &&
                           pu.y >= -half.y - pad;
                if (c == 1)
                    continue;
                Point raw = (w.center + rotate(ap.offset, co, -si) - ap.offset) * factor + shift;
                Point site = bsites[3 * (c / 2)];
                Point delta{periodic(site.x - raw.x, pitch), periodic(site.y - raw.y, pitch)};
                Point phase = rotate(delta, co, si);
                int jx = int(std::floor(mod(phase.x, pitch) * grid / pitch + .5)) % grid,
                    jy = int(std::floor(mod(phase.y, pitch) * grid / pitch + .5)) % grid;
                hist[c / 2](jy, jx) += float(w.weight);
            }
        }
        if (!reaches)
            continue;
        for (auto &h : hist) {
            cv::Mat spec;
            cv::dft(h, spec, cv::DFT_COMPLEX_OUTPUT);
            info.spectra.push_back(std::move(spec));
        }
        patches.push_back(std::move(info));
    }
    if (std::any_of(patches.begin(), patches.end(), [](auto &p) { return !p.sky; }))
        patches.erase(std::remove_if(patches.begin(), patches.end(), [](auto &p) { return p.sky; }),
                      patches.end());
    if (patches.empty())
        return {gaussian ? .45 : .90, 0, 0, QStringLiteral("没有可用的 AP 帧")};
    const int count = int(patches.size());
    const int workers = std::clamp(cv::getNumThreads(), 1, std::min(count, 12));
    auto evaluate = [&](double p) {
        std::vector<cv::Mat> kernels;
        for (int a = 0; a < colors; a++) {
            cv::Mat1f axis(grid, 1);
            for (int x = 0; x < grid; x++)
                axis(x) = float(kernel1d(periodic(x * double(pitch) / grid, pitch), pitch, p,
                                         .5 * plan.colorScale[2 * a] / s.scale, gaussian));
            cv::Mat response;
            cv::dft(axis * axis.t(), response, cv::DFT_COMPLEX_OUTPUT);
            kernels.push_back(response);
        }
        Values minima(count), variations(count);
        cv::parallel_for_(
            cv::Range(0, count),
            [&](const cv::Range &range) {
                cv::Mat convolution, response;
                for (int i = range.start; i < range.end; ++i) {
                    if (cancel.poll())
                        return;
                    const auto &ap = patches[i];
                    double minWeight = INFINITY, var = 0;
                    for (int a = 0; a < colors; a++) {
                        cv::mulSpectrums(kernels[a], ap.spectra[a], convolution, 0);
                        cv::dft(convolution, response, cv::DFT_INVERSE | cv::DFT_REAL_OUTPUT | cv::DFT_SCALE);
                        cv::Scalar m, sd;
                        cv::meanStdDev(response, m, sd);
                        double floor;
                        cv::minMaxLoc(response, &floor, nullptr);
                        double avg = std::max(m[0], 1e-12);
                        minWeight = std::min(minWeight, std::max(0., floor / avg));
                        var = std::max(var, sd[0] / avg);
                    }
                    minima[i] = minWeight;
                    variations[i] = var;
                }
            },
            workers);
        cancel.check();
        const int holes = int(std::count_if(minima.begin(), minima.end(), [](double v) { return v < 1e-6; }));
        return std::make_tuple(holes, percentile(variations, .90), percentile(minima, .1),
                               *std::min_element(minima.begin(), minima.end()));
    };
    double maxCV = gaussian ? (rotated ? .13 : .30) : .21,
           minWeight = gaussian ? (rotated ? .25 : .5) : .20;
    std::tuple<int, double, double, double> best{INT_MAX, 0, 0, 0};
    KernelAdvice advice;
    for (size_t j = 0; j < widths.size(); j++) {
        report(progress, int(25 + 40 * j / widths.size()), QStringLiteral("评估 AP 权重分布"));
        double width = widths[j];
        auto [holes, cv, weak, worst] = evaluate(width);
        auto key = std::make_tuple(holes, cv, -weak, width);
        bool ok = !holes && weak >= minWeight && cv <= maxCV;
        if (ok || key < best) {
            best = key;
            advice = {width, cv, worst, {}};
        }
        if (ok)
            break;
    }
    bool holes = false;
    if (verifyCoverage) {
        auto anyHoles = [&](double width) {
            if (workers == 1) {
                for (const auto &ap : patches) {
                    bool found = hasHoles(ap, plan, crop, out, s, bayer, width, angles, progress, cancel);
                    cancel.check();
                    if (found)
                        return true;
                }
                return false;
            }
            // Only the caller invokes the progress callback. Limit speculative work
            // on narrow kernels where the first failing patch ends the search.
            std::atomic<bool> found{false};
            for (int start = 0; start < count; start += workers * 2) {
                report(progress, 85, QStringLiteral("核验实际投影覆盖"));
                cv::parallel_for_(
                    cv::Range(start, std::min(count, start + workers * 2)),
                    [&](const cv::Range &range) {
                        for (int i = range.start; i < range.end && !found.load(std::memory_order_relaxed);
                             ++i)
                            if (hasHoles(patches[i], plan, crop, out, s, bayer, width, angles, {}, cancel))
                                found.store(true, std::memory_order_relaxed);
                    },
                    workers);
                cancel.check();
                if (found.load(std::memory_order_relaxed))
                    return true;
            }
            return false;
        };
        holes = anyHoles(advice.width);
        if (holes && advice.width < widths.back()) {
            int lo = int(std::find(widths.begin(), widths.end(), advice.width) - widths.begin()),
                hi = int(widths.size()) - 1;
            holes = anyHoles(widths[hi]);
            if (!holes)
                while (hi - lo > 1) {
                    int mid = (lo + hi) / 2;
                    if (anyHoles(widths[mid]))
                        lo = mid;
                    else
                        hi = mid;
                }
            advice.width = widths[hi];
            auto [ignored, cv, weak, worst] = evaluate(advice.width);
            advice.cv = cv;
            advice.minRelative = worst;
        }
        if (holes) {
            advice.minRelative = 0;
            advice.reason = QStringLiteral("核 %1 仍在 AP 内区检出空洞，建议降低倍率或增加不同亚像素位置的帧")
                                .arg(advice.width, 0, 'f', 2);
            return advice;
        }
    }
    QString coverage;
    if (verifyCoverage) {
        QString prefix = rotated ? QStringLiteral("消旋后") : transformed ? QStringLiteral("色差校正后") : QString();
        coverage = QStringLiteral("，%1AP 内区覆盖通过").arg(prefix);
    }
    advice.reason =
        QStringLiteral("推荐核 %1，%2 个 AP，权重 CV P90 %3%4")
            .arg(advice.width, 0, 'f', 2)
            .arg(patches.size())
            .arg(advice.cv, 0, 'f', 2)
            .arg(coverage);
    return advice;
}

std::vector<int> included(const Sequence &data) {
    std::vector<int> idx;
    for (size_t k = 0; k < data.frames.size(); k++)
        if (data.frames[k].included)
            idx.push_back(int(k));
    return idx;
}
} // namespace
KernelAdvice recommendKernel(const Sequence &seq, const Alignment &al, const Settings &s,
                             const Progress &observer) {
    if (!al.aps.empty())
        return lunarAdvice(seq, al, s, select(seq, al, s, observer), true, observer);
    auto idx = included(seq);
    retainTopFrames(idx, seq, &al, s.keep);
    return compactAdvice(seq, al, s, idx);
}
KeepAdvice recommendKeep(const Sequence &data, const Alignment &al, const Settings &s,
                         const Progress &progress) {
    const bool bayer = isBayer(data, s), is8 = data.rawMax <= 255.5, lunar = !al.aps.empty();
    auto valid = included(data);
    const int n = int(valid.size());
    if (n == 0)
        return {50, 0, s.kernel == "square" ? .9 : .45, QStringLiteral("无有效帧，使用默认 50%")};
    Alignment sub;
    int local = n;
    Values curve;
    if (lunar) {
        std::vector<int> aps;
        bool textured = std::any_of(al.aps.begin(), al.aps.end(), [](auto &ap) { return ap.textured; });
        bool lit = std::any_of(al.aps.begin(), al.aps.end(),
                               [&](auto &ap) { return (!textured || ap.textured) && !ap.sky; });
        for (size_t k = 0; k < al.aps.size(); k++)
            if ((!textured || al.aps[k].textured) && (!lit || !al.aps[k].sky))
                aps.push_back(int(k));
        sub.reference = al.reference;
        sub.apSize = al.apSize;
        sub.shifts = al.shifts;
        sub.lunarRotation = al.lunarRotation;
        sub.colorOffset = al.colorOffset;
        sub.colorScale = al.colorScale;
        int kSample = std::min(int(aps.size()), 120);
        for (int k = 0; k < kSample; k++)
            sub.aps.push_back(al.aps[aps[kSample < 2 ? 0 : int(k * (aps.size() - 1.) / (kSample - 1))]]);
        Settings full = s;
        full.keep = 1;
        auto plan = select(data, sub, full, progress);
        Values counts;
        std::vector<Values> normalized;
        for (size_t m = 0; m < plan.patches.size(); m++) {
            auto &windows = plan.patches[m].windows;
            if (windows.empty())
                continue;
            counts.push_back(double(windows.size()));
            Values q;
            for (auto &w : windows) {
                double v = sub.aps[m].scores.at(w.frame);
                if (std::isfinite(v))
                    q.push_back(v);
            }
            if (q.empty())
                continue;
            double med = percentile(q, .5), avg = std::accumulate(q.begin(), q.end(), 0.) / q.size(),
                   var = 0;
            Values dev;
            for (double v : q) {
                dev.push_back(std::abs(v - med));
                var += (v - avg) * (v - avg);
            }
            double denom =
                std::max({1.4826 * percentile(std::move(dev), .5), std::sqrt(var / q.size()), 1.e-9});
            for (double &v : q)
                v = (v - med) / denom;
            std::sort(q.rbegin(), q.rend());
            normalized.push_back(std::move(q));
        }
        if (counts.empty())
            return {50, 0, s.kernel == "square" ? .9 : .45, QStringLiteral("所评估的 AP 没有可用帧")};
        local = iround(percentile(counts, .5));
        for (int i = 0; i < local; i++) {
            Values column;
            for (const auto &q : normalized) {
                double p = local == 1 ? 0. : i * (q.size() - 1.) / (local - 1);
                size_t lo = size_t(p), hi = std::min(lo + 1, q.size() - 1);
                column.push_back(q[lo] + (p - lo) * (q[hi] - q[lo]));
            }
            curve.push_back(column.empty() ? 0. : percentile(std::move(column), .5));
        }
    } else {
        // Ties at the cutoff use the same later frames as retainTopFrames.
        std::stable_sort(valid.begin(), valid.end(),
                         [&](int a, int b) { return al.scores.at(a) < al.scores.at(b); });
        std::reverse(valid.begin(), valid.end());
        for (int k : valid)
            curve.push_back(al.scores.at(k));
    }
    int clean =
        std::max((local + 1) / 2,
                 int(std::count_if(curve.begin(), curve.end(), [](double v) { return v >= -1.25; })));
    int maxPct = std::clamp(iround(100. * clean / local), 5, 100);
    std::set<int> percents;
    if (!lunar && n <= 40) {
        int lo = std::max(std::min(clean, 8), iround(.5 * n));
        for (int k = lo; k <= clean; k++)
            percents.insert(std::clamp(iround(100. * k / n), 5, 100));
    } else {
        int minKeep = std::min(clean, lunar ? (bayer ? 20 : 10) : (bayer ? 24 : 12));
        for (int p : {10, 15, 20, 25, 30, 35, 40, 50, 60, 70, 80, 90})
            if ((!lunar || p >= 15) && p <= maxPct && retainedFrameCount(local, p / 100.) >= minKeep)
                percents.insert(p);
        percents.insert(maxPct);
    }
    struct Candidate {
        int percent, count;
        double width, cv, cut;
    };
    std::vector<Candidate> cs;
    for (int p : percents) {
        report(progress, int(100 * cs.size() / percents.size()), QStringLiteral("评估保留比例 %1%").arg(p));
        int count = retainedFrameCount(local, p / 100.);
        KernelAdvice advice;
        if (lunar) {
            Settings setting = s;
            setting.keep = p / 100.;
            auto plan = select(data, sub, setting, progress);
            Values sizes;
            for (auto &ap : plan.patches)
                if (!ap.windows.empty())
                    sizes.push_back(double(ap.windows.size()));
            count = iround(percentile(std::move(sizes), .5));
            const int stagePercent = int(100 * cs.size() / percents.size());
            Progress check = [&](int, const QString &) {
                report(progress, stagePercent, QStringLiteral("评估保留比例 %1%").arg(p));
            };
            advice = lunarAdvice(data, sub, setting, plan, false, check);
        } else
            advice = compactAdvice(data, al, s, std::vector<int>(valid.begin(), valid.begin() + count));
        cs.push_back({p, count, advice.width, advice.cv, curve.at(std::min(local, count) - 1)});
    }
    Candidate chosen = cs.front();
    if (!lunar && (n <= 40 || s.mode == Mode::Transit)) {
        double best = std::min_element(cs.begin(), cs.end(), [](auto &a, auto &b) {
                          return a.width < b.width;
                      })->width;
        bool good = std::any_of(cs.begin(), cs.end(),
                                [&](auto &c) { return c.width <= best + 1e-6 && c.cut >= -1.; });
        for (auto c : cs)
            if (c.width <= best + 1e-6 && (!good || c.cut >= -1.))
                chosen = c;
    } else {
        int target = lunar ? (bayer ? (is8 ? 75 : 55) : (is8 ? 50 : 35)) : (bayer ? (is8 ? 150 : 90) : 60);
        int preferred =
            std::min(clean, lunar ? (bayer ? (is8 ? 36 : 28) : 16) : (bayer ? (is8 ? 48 : 40) : 20));
        if (std::any_of(cs.begin(), cs.end(), [](auto c) { return c.cut >= -.35; }))
            cs.erase(std::remove_if(cs.begin(), cs.end(), [](auto c) { return c.cut < -.35; }), cs.end());
        if (std::any_of(cs.begin(), cs.end(), [&](auto c) { return c.count >= preferred; }))
            cs.erase(std::remove_if(cs.begin(), cs.end(), [&](auto c) { return c.count < preferred; }),
                     cs.end());
        double best =
            std::min_element(cs.begin(), cs.end(), [](auto a, auto b) { return a.width < b.width; })->width;
        double hi = percentile(curve, .95), lo = percentile(curve, .05), span = std::max(hi - lo, 1.e-9),
               bestScore = -1;
        for (double &v : curve)
            v = std::clamp((v - lo) / span, 0., 1.1);
        for (auto c : cs) {
            int nQ = std::min(c.count, local);
            double avg = std::accumulate(curve.begin(), curve.begin() + nQ, 0.) / nQ, cut = curve[nQ - 1];
            double snr = std::sqrt(double(std::min(c.count, target)) / target),
                   cv = 1 / (1 + .55 * std::max(0., c.cv - .12));
            double knee = cut >= .45 ? 1 : std::max(.45, .45 + .55 / .45 * cut);
            double score = snr * cv * (.25 + .75 * avg) * knee / (1 + 2.5 * std::max(0., c.width - best));
            if (score > bestScore) {
                bestScore = score;
                chosen = c;
            }
        }
    }
    return {chosen.percent, chosen.count, chosen.width,
            (lunar ? QStringLiteral("推荐保留 %1%（AP 中位数 %2 帧）")
                   : QStringLiteral("推荐保留 %1%（%2 帧）"))
                .arg(chosen.percent)
                .arg(chosen.count)};
}
} // namespace astro
