#include "lunar_registration.hpp"
#include "math.hpp"
#include "splat.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <opencv2/imgproc.hpp>

namespace {
void check(bool condition, const char *description) {
    if (!condition)
        throw std::runtime_error(description);
}

astro::Sequence makeSequence() {
    constexpr int side = 96;
    astro::Sequence seq;
    seq.sensor = {side, side};
    seq.rawMax = 4095;
    cv::Mat terrain(side, side, CV_16U);
    for (int y = 0; y < side; ++y)
        for (int x = 0; x < side; ++x)
            terrain.at<uint16_t>(y, x) =
                uint16_t(1400 + 260 * std::cos(x / 3.3 + y / 6.7) + 130 * std::sin(y / 3.8) +
                         80 * std::cos(x / 11.7 - y / 4.8) + 17 * std::sin(x * y * .17));
    for (int k = 0; k < 5; ++k) {
        astro::Frame f;
        int dx = k == 1 ? 2 : 0;
        f.raw = terrain.clone();
        if (dx) {
            for (int y = 0; y < side; ++y) {
                auto *row = f.raw.ptr<uint16_t>(y);
                std::rotate(row, row + side - dx, row + side);
            }
        }
        if (k == 2)
            f.raw.setTo(0);
        f.centroid = astro::Point(side / 2 + dx, side / 2);
        f.lap = k == 0 ? 10 : 0;
        f.included = k != 4;
        seq.frames.push_back(std::move(f));
    }
    return seq;
}

void testNonfiniteLocalShift() {
    auto seq = makeSequence();
    cv::Mat ref;
    seq.frames.front().raw.convertTo(ref, CV_32F);
    astro::AP ap;
    ap.center = {48, 48};
    ap.shifts.resize(seq.frames.size());
    std::vector<double> alphas(seq.frames.size(), 1.);
    alphas[1] = std::numeric_limits<double>::quiet_NaN();
    try {
        astro::lunar::fitLocal(ap, seq, ref, "", 32, {0, 1},
                              std::vector<astro::Point>(seq.frames.size()), alphas);
    } catch (const std::runtime_error &) {
        return;
    }
    throw std::runtime_error("Nonfinite local fit reached the sampling stage");
}

void testLocalFitAndRejectedFrames() {
    auto seq = makeSequence();
    astro::Settings settings;
    settings.apSize = 32;
    settings.correctColor = false;
    settings.pattern = "";
    auto ar = astro::alignLunar(seq, settings, {});
    check(ar.reference == 0, "reference index");
    check(ar.apSize == 32 && ar.aps.size() == 25, "AP grid size");
    check(std::abs((ar.shifts[1] - ar.shifts[0]).x - 2) < .01, "positive sensor drift");
    check(ar.alphas[2] > .34 && ar.alphas[2] < .36, "blank frame normalization floor");
    size_t textured = 0;
    for (const auto &ap : ar.aps) {
        check(ap.valid[0] && !ap.valid[4], "manual exclusion");
        check(ap.shifts[2] == astro::Point(), "rejected fit inherited a local offset");
        check(std::isfinite(ap.scores[0]), "finite scores");
        if (ap.textured)
            ++textured;
    }
    check(textured > 0, "textured APs");
    for (auto &f : seq.frames)
        f.included = false;
    bool rejected = false;
    try {
        astro::alignLunar(seq, settings, {});
    } catch (const std::invalid_argument &) {
        rejected = true;
    }
    check(rejected, "an empty selection must fail");
}

void testFlatSurface() {
    auto seq = makeSequence();
    for (auto &f : seq.frames)
        f.raw.setTo(27);
    astro::Settings s;
    s.apSize = 32;
    s.correctColor = false;
    for (const char *pattern : {"GBRG", "GRBG", "RGGB", "BGGR"}) {
        s.pattern = pattern;
        auto ar = astro::alignLunar(seq, s, {});
        for (const auto &ap : ar.aps) {
            check(!ap.textured, "flat field had texture");
            for (auto p : ap.shifts)
                check(p == astro::Point(), "flat field had local drift");
            for (double score : ap.scores)
                check(score == 0, "flat field had energy");
        }
    }
}

void testPhaseCorrelationOnOverlapSizes() {
    // Fractional-pixel wrap shift. Expected peaks are from core.extractor._phase_corr_2d.
    struct Case {
        int width, height;
        astro::Point expected;
    };
    for (auto c : {Case{257, 263, {3.116615685664, -1.999760420929}},
                   Case{256, 263, {3.116614465171, -2.000411344333}},
                   Case{257, 256, {3.116405334232, -2.000125869943}},
                   Case{256, 256, {3.117154865065, -1.999846012968}}}) {
        cv::Mat reference(c.height, c.width, CV_64F), moving(reference.size(), CV_64F);
        for (int y = 0; y < c.height; ++y)
            for (int x = 0; x < c.width; ++x)
                reference.at<double>(y, x) = (31 * x + 43 * y + 13 * x * y + 7 * x * x) % 251;
        for (int y = 0; y < c.height; ++y) {
            const auto *r = reference.ptr<double>((y + 2) % c.height);
            for (int x = 0; x < c.width; ++x)
                moving.at<double>(y, x) =
                    .75 * r[(x + c.width - 3) % c.width] + .25 * r[(x + c.width - 4) % c.width];
        }
        check(cv::norm(astro::phaseShift(reference, moving) - c.expected) < 1.e-8,
              "phase shift differs from the original-size real FFT reference");
    }
}

void testScanStatistics() {
    cv::Mat1f pixels(13, 17);
    cv::RNG input(193);
    input.fill(pixels, cv::RNG::UNIFORM, 1., 200.);
    const auto original = pixels.clone();
    const auto interpolated = astro::green(pixels, "GBRG");
    check(cv::norm(pixels, original, cv::NORM_INF) == 0 && interpolated.data != pixels.data,
          "green interpolation modified the input sensor pixels");
    for (const auto size : {cv::Size(1032, 1032), cv::Size(1030, 94), cv::Size(99, 83)}) {
        for (int type : {CV_8UC1, CV_16UC1, CV_8UC3, CV_32FC1}) {
            cv::Mat sensor(size, type);
            cv::RNG rng(8237);
            rng.fill(sensor, cv::RNG::UNIFORM, 0, 127);
            sensor.row(size.height - 1).setTo(cv::Scalar::all(249));
            sensor.col(size.width - 1).setTo(cv::Scalar::all(251));
            for (int crop : {-2, -1, 48}) {
                astro::Sequence seq;
                seq.sensor = size;
                seq.frames.emplace_back().raw = sensor;
                astro::Settings settings;
                settings.crop = crop;
                astro::extract(seq, settings);
                const auto &frame = seq.frames.front();
                const auto region = sensor(cv::Rect(frame.origin, frame.raw.size()));
                // Match the original scan layout: explicit crops were contiguous copies.
                const auto plane = astro::trackingPlane(crop == -2 ? region : region.clone());
                double peak;
                cv::minMaxLoc(plane, nullptr, &peak);
                const double mean = cv::mean(plane)[0];
                check(std::abs(frame.flux - mean) < 1.e-10 && frame.peak == peak,
                      "scan statistics must cover the exact tracking-plane crop");
                if (frame.raw.size() == size)
                    check(frame.raw.data == sensor.data, "whole sensor was copied during extraction");
            }
        }
    }
    cv::Mat sensor(30, 35, CV_16U);
    cv::RNG rng(5923);
    rng.fill(sensor, cv::RNG::UNIFORM, 20000, 65000);
    auto roi = sensor(cv::Rect(1, 2, 32, 27));
    for (int bin : {2, 3, 4, 5}) {
        const auto result = astro::binMean(roi, bin, true);
        for (int y = 0; y < result.rows; ++y)
            for (int x = 0; x < result.cols; ++x)
                check(std::abs(result.at<double>(y, x) -
                               cv::mean(roi(cv::Rect(x * bin, y * bin, bin, bin)))[0]) < 1.e-10,
                      "integer binning changed the block average");
    }
}

void testParallelTrackingJump() {
    astro::Sequence seq;
    seq.sensor = {192, 144};
    cv::Mat terrain(seq.sensor, CV_16U);
    cv::RNG rng(111);
    rng.fill(terrain, cv::RNG::UNIFORM, 0, 4000);
    for (int dx : {0, 4, 36, 40, 72, 76, 42, 38, 10, 6}) {
        const cv::Matx23d shift(1, 0, dx, 0, 1, 0);
        cv::warpAffine(terrain, seq.frames.emplace_back().raw, shift, seq.sensor, cv::INTER_NEAREST,
                       cv::BORDER_WRAP);
    }
    astro::Settings settings;
    settings.crop = 96;
    auto serial = seq;
    const int initial = cv::getNumThreads();
    cv::setNumThreads(1);
    astro::extract(serial, settings);
    cv::setNumThreads(4);
    astro::extract(seq, settings);
    cv::setNumThreads(initial);
    check(serial.frames[2].centroid.x > 126 && serial.frames[4].centroid.x > 160,
          "fixture must change the tracking reference inside a batch");
    for (size_t i = 0; i < seq.frames.size(); ++i) {
        const auto &a = serial.frames[i], &b = seq.frames[i];
        check(a.centroid == b.centroid && a.origin == b.origin && a.included == b.included &&
                  a.lap == b.lap && a.flux == b.flux && a.peak == b.peak &&
                  cv::norm(a.raw, b.raw, cv::NORM_INF) == 0,
              "batched tracking changed the crop or statistics after a jump");
    }
}

void testParallelAlignment() {
    astro::Sequence seq;
    seq.sensor = {192, 160};
    seq.rawMax = 65535;
    for (int k = 0; k < 5; ++k) {
        auto &raw = seq.frames.emplace_back().raw;
        raw.create(seq.sensor, CV_16U);
        for (int y = 0; y < raw.rows; ++y)
            for (int x = 0; x < raw.cols; ++x) {
                const double u = x + .4 * k + ((x % 2 == y % 2) ? .6 : 0.);
                raw.at<uint16_t>(y, x) = uint16_t(10000 + 2300 * std::sin(.14 * u + .11 * y)
                                                  + 1700 * std::cos(.08 * u - .2 * y));
            }
    }
    astro::Settings settings;
    settings.apSize = 32;
    astro::extract(seq, settings);
    const int initialThreads = cv::getNumThreads();
    cv::setNumThreads(1);
    const auto serial = astro::alignLunar(seq, settings, {});
    cv::setNumThreads(4);
    const auto parallel = astro::alignLunar(seq, settings, {});
    cv::setNumThreads(initialThreads);
    check(serial.shifts == parallel.shifts && serial.alphas == parallel.alphas &&
              serial.reference == parallel.reference && serial.aps.size() == parallel.aps.size() &&
              serial.colorOffset == parallel.colorOffset && serial.colorScale == parallel.colorScale,
          "thread count changed CFA registration or reference");
    for (size_t i = 0; i < serial.aps.size(); ++i) {
        const auto &a = serial.aps[i], &b = parallel.aps[i];
        check(a.shifts == b.shifts && a.valid == b.valid && a.scores == b.scores,
              "thread count changed AP registration or quality");
    }
}

void testAutomaticAPArea() {
    astro::Sequence seq;
    seq.sensor = {320, 256};
    seq.rawMax = 4095;
    astro::Settings s;
    s.pattern.clear();
    for (int k = 0; k < 2; ++k) {
        cv::Mat raw(seq.sensor, CV_32F);
        for (int y = 0; y < raw.rows; ++y)
            for (int x = 0; x < raw.cols; ++x) {
                const double u = x - k * .9 * std::sin(y / 42.);
                raw.at<float>(y, x) = float(1000 + 140 * std::sin(u / 4.5 + y / 7.1)
                                            + 110 * std::cos(u / 8.3 - y / 5.4));
            }
        seq.frames.emplace_back().raw = raw;
    }
    astro::extract(seq, s);
    auto a = astro::alignLunar(seq, s, {});
    check(a.apSize == 48, "well textured terrain should support a smaller automatic AP");
    std::vector<double> errors;
    for (const auto &ap : a.aps) {
        if (!ap.textured || ap.center.x < 40 || ap.center.x > 280 ||
            ap.center.y < 40 || ap.center.y > 216)
            continue;
        const auto measured = a.shifts[1] - a.shifts[0] + ap.shifts[1] - ap.shifts[0];
        errors.push_back(cv::norm(measured - astro::Point(.9 * std::sin(ap.center.y / 42.), 0)));
    }
    check(!errors.empty() && astro::percentile(errors, .5) < .15, "automatic AP lost known local motion");
    seq.frames.resize(1);
    auto &raw = seq.frames.front().raw;
    cv::Mat sky(raw.size(), CV_8U, cv::Scalar(255));
    cv::circle(sky, {160, 128}, 64, cv::Scalar(0), -1);
    raw.setTo(0, sky);
    check(astro::alignLunar(seq, s, {}).apSize == 48, "sky should not dilute on-target texture");
    for (int y = 0; y < raw.rows; ++y)
        raw.row(y).setTo(1000 + 2 * std::cos(y * .1));
    check(astro::alignLunar(seq, s, {}).apSize == 96, "one-direction terrain needs a larger AP");
    s.apSize = 64;
    check(astro::alignLunar(seq, s, {}).apSize == 64, "manual AP size changed");
}

void testLunarDerotation() {
    // Four bright landmarks on a textured disk. At 2x the first and last three
    // frames differ by 4.19 tangential pixels before registration.
    const cv::Point axes[] = {{1, 0}, {0, 1}, {-1, 0}, {0, -1}};
    constexpr int side = 256, radius = 80;
    for (double rate : {-1., 1.}) {
        astro::Sequence seq;
        seq.sensor = {side, side};
        seq.rawMax = 4095;
        for (int k = 0; k < 9; ++k) {
            auto &frame = seq.frames.emplace_back();
            frame.seconds = 15. * k;
            const double theta = rate * (frame.seconds / 60. - 1.) * astro::pi / 180.;
            const double c = std::cos(theta), s = std::sin(theta);
            frame.raw = cv::Mat::zeros(seq.sensor, CV_16U);
            for (int y = 0; y < side; ++y)
                for (int x = 0; x < side; ++x) {
                    const int dx = x - side / 2, dy = y - side / 2;
                    if (dx * dx + dy * dy > 111 * 111)
                        continue;
                    const double u = c * dx + s * dy, v = -s * dx + c * dy;
                    double value = 900 + 140 * std::sin(.52 * u + .15 * v) + 130 * std::sin(.45 * v - .13 * u)
                                   + 90 * std::cos(.87 * v - .63 * u) + 130 * std::cos(.25 * u + .14 * v);
                    for (auto axis : axes) {
                        const auto d = astro::Point(u, v) - astro::Point(axis * radius);
                        value += 2800 * std::exp(-d.dot(d) / 6.);
                    }
                    frame.raw.at<uint16_t>(y, x) = uint16_t(value);
                }
        }
        astro::Settings cfg;
        cfg.pattern = "GBRG";
        cfg.apSize = 48;
        cfg.keep = 1.;
        cfg.correctColor = cfg.normalize = false;
        astro::extract(seq, cfg);
        seq.frames[3].lap = 1.e7; // Reference deliberately differs from the midpoint.
        const auto alignment = astro::align(seq, cfg);
        cfg.rotationRate = rate; // Like automatic rotation, supplied after AP fitting.
        const auto plan = astro::select(seq, alignment, cfg);
        check(plan.angles.front() == rate && plan.angles.back() == -rate, "Incorrect field rotation");
        auto tangentialPositions = [&](int start) {
            auto subset = plan; // Keep the same registration and time origin across both stacks.
            for (auto &patch : subset.patches) {
                auto &w = patch.windows;
                w.erase(std::remove_if(w.begin(), w.end(), [start](const auto &item) {
                    return item.frame < start || item.frame >= start + 3;
                }), w.end());
            }
            const auto image = astro::projectLunar(seq, alignment, subset, cfg, {});
            std::array<double, 4> offsets{};
            for (int i = 0; i < 4; ++i) {
                const auto center = cv::Point(side, side) + axes[i] * (2 * radius);
                double total = 0;
                for (int y = -12; y <= 12; ++y)
                    for (int x = -12; x <= 12; ++x) {
                        const auto p = center + axes[i] * x + axes[(i + 1) % 4] * y;
                        const double w = std::max(0., image.planes[1].at<float>(p) - .36);
                        offsets[i] += w * y;
                        total += w;
                    }
                check(total > 5, "Lunar landmark missing from reconstruction");
                offsets[i] /= total;
            }
            return offsets;
        };
        const auto first = tangentialPositions(0), last = tangentialPositions(6);
        for (int i = 0; i < 4; ++i)
            check(std::abs(first[i] - last[i]) < 1., "Residual lunar rotation after AP reconstruction");
    }
}
} // namespace

int main() {
    try {
        testNonfiniteLocalShift();
        testLocalFitAndRejectedFrames();
        testFlatSurface();
        testPhaseCorrelationOnOverlapSizes();
        testScanStatistics();
        testParallelTrackingJump();
        testParallelAlignment();
        testAutomaticAPArea();
        testLunarDerotation();
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
