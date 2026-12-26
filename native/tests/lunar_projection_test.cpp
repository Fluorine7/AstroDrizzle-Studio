#include "splat.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
using namespace astro;

void check(bool pass, const char *message) {
    if (!pass)
        throw std::runtime_error(message);
}

struct Fixture {
    Sequence seq;
    Alignment alignment;
    Settings settings;
    Fixture() {
        constexpr int width = 16, height = 12, frames = 9;
        seq.sensor = {20, 16};
        seq.rawMax = 255;
        alignment.apSize = 8;
        alignment.colorScale = {1.003, 1, .998};
        alignment.colorOffset = {Point(.32, -.06), Point{}, Point(-.19, .38)};
        settings.pattern = "BGGR";
        settings.qualityWeights = true;
        settings.kernelWidth = .55;
        for (int k = 0; k < frames; ++k) {
            Frame f;
            f.raw = cv::Mat(height, width, CV_8U);
            for (int y = 0; y < height; ++y)
                for (int x = 0; x < width; ++x)
                    f.raw.at<unsigned char>(y, x) = (11 * k + 3 * x + 5 * y + 2 * x * y) % 250;
            f.origin = {double(2 * (k % 2)), double(2 * ((k / 2) % 2))};
            f.seconds = .5 * k;
            f.included = k != 5;
            Point drift{k % 3 - .7, k % 4 * .23 - .4};
            alignment.shifts.push_back(drift + f.origin + Point(8, 6));
            alignment.alphas.push_back(1. + k * .011);
            seq.frames.push_back(std::move(f));
        }
        const std::array<Point, 3> coordinates{Point(3, 4), Point(9, 7), Point(12, 8)};
        for (int m = 0; m < 3; ++m) {
            AP ap;
            ap.center = coordinates[m];
            ap.sky = m == 1;
            for (int k = 0; k < frames; ++k) {
                ap.shifts.emplace_back((k % 2 + m) * .13, -(k % 3 - m) * .29);
                ap.scores.push_back(4 + (k % 3) * .07 - m * .02 + k * .001);
                ap.valid.push_back(!(m == 1 && k == 6));
            }
            alignment.aps.push_back(std::move(ap));
        }
    }
};

struct Baseline {
    const char *kernel;
    double angle, scale;
    std::vector<int> firstAP;
    std::array<double, 3> flux, coverage, pixel, pixelWeight;
};

void testReferenceResult(const Baseline &expected) {
    Fixture f;
    auto &s = f.settings;
    s.recenterBayer = false; // Original Python projection baseline.
    s.kernel = expected.kernel;
    s.scale = expected.scale;
    // The Python fixture uses a deliberately tiny canvas, below the automatic minimum.
    s.outputSize = {int(16 * s.scale), int(12 * s.scale)};
    s.epochOffset = expected.angle;
    auto plan = selectLunar(f.seq, f.alignment, s);
    std::vector<std::vector<int>> selected;
    for (const auto &patch : plan.patches) {
        selected.emplace_back();
        for (const auto &w : patch.windows)
            selected.back().push_back(w.frame);
    }
    check(selected == std::vector<std::vector<int>>{expected.firstAP, {2, 4, 7, 8}, {2, 4, 6, 7, 8}},
          "Per-AP selection differs from Python");
    auto result = projectLunar(f.seq, f.alignment, plan, s, {});
    for (int c = 0; c < 3; c++) {
        check(std::abs(cv::sum(result.planes[c])[0] - expected.flux[c]) < 3e-5, "Linear plane sum");
        check(std::abs(cv::sum(result.weights[c])[0] - expected.coverage[c]) < 6e-5, "Coverage sum");
        check(std::abs(result.planes[c].at<float>(7, 8) - expected.pixel[c]) < 5e-7,
              "Asymmetric raw CFA detail");
        check(std::abs(result.weights[c].at<float>(7, 8) - expected.pixelWeight[c]) < 5e-7, "Local weight");
    }
}

void testMonoAndDecodedRGB() {
    for (int channels : {1, 3}) {
        Fixture f;
        f.settings.pattern.clear();
        f.settings.normalize = false;
        f.settings.kernel = "square";
        f.settings.epochOffset = 7.5;
        f.settings.scale = 1.5;
        f.settings.outputSize = {29, 21};
        for (auto &frame : f.seq.frames) {
            const auto type = channels == 3 ? CV_16UC3 : CV_16U;
            frame.raw = cv::Mat(12, 16, type, cv::Scalar(13, 81, 215));
        }
        auto plan = selectLunar(f.seq, f.alignment, f.settings);
        auto out = project(f.seq, f.alignment, plan, f.settings, {});
        check(!out.gridSuppressed && !out.bayerRecentered, "Grid correction applied to non-Bayer data");
        check(int(out.planes.size()) == channels && out.planes[0].size() == cv::Size(29, 21),
              "Output frame shape");
        for (int c = 0; c < channels; c++) {
            cv::Mat covered = out.weights[c] > 1e-12f;
            check(cv::countNonZero(covered) > 0 && cv::countNonZero(covered) < 29 * 21,
                  "Clipped rotated support");
            const double target = std::array<double, 3>{13, 81, 215}[c] / 255.;
            check(cv::norm(out.planes[c], cv::Mat(out.planes[c].size(), CV_32F, cv::Scalar(target)),
                           cv::NORM_INF, covered) < 4e-7,
                  "Constant flux through rotated square");
            check(cv::norm(out.planes[c], cv::NORM_INF, ~covered) == 0, "Nonzero uncovered pixel");
        }
    }
}

// Every half-pixel phase bin is populated, but the centers of the samples
// within those bins differ. A neutral ramp should not turn into colored stripes.
void testBayerRamp(bool rotated, const std::string &pattern = "GRBG") {
    for (double scale : {1., 1.5, 2., 2.5, 3., 4.}) {
        Settings s;
        s.scale = scale;
        s.pattern = pattern;
        s.kernelWidth = .45;
        s.normalize = false;
        Sequence seq;
        seq.rawMax = 1;
        seq.sensor = {96, 96};
        Sampling plan;
        plan.side = 80;
        plan.patches.push_back({{}, {}});
        for (int k = 0; k < 16; ++k) {
            const auto shift = [](int i) { return .5 * i - 1 + (i < 2 ? .17 : -.17); };
            const Point center(48 + shift(k % 4), 48 + shift(k / 4));
            plan.patches[0].windows.push_back({k, center, {8, 8}, 1});
            plan.angles.push_back(rotated ? .08 * (k - 7.5) : 0.);
            const double angle = plan.angles.back() * CV_PI / 180;
            const double gx = .004 * std::cos(angle) + .003 * std::sin(angle);
            const double gy = .003 * std::cos(angle) - .004 * std::sin(angle);
            for (auto &offsets : plan.colorOffset)
                offsets.emplace_back();
            Frame frame;
            frame.raw.create(seq.sensor, CV_32F);
            for (int y = 0; y < frame.raw.rows; ++y)
                for (int x = 0; x < frame.raw.cols; ++x)
                    frame.raw.at<float>(y, x) = float(.5 + gx * (x - center.x) + gy * (y - center.y));
            seq.frames.push_back(std::move(frame));
        }
        // Exercise the projection alone, before the color-ratio filter.
        const auto im = projectLunar(seq, {}, plan, s, {});
        s.recenterBayer = false;
        const auto before = projectLunar(seq, {}, plan, s, {});
        check(im.bayerRecentered && !before.bayerRecentered, "Incorrect sampling correction flag");
        check(cv::norm(im.planes[1], before.planes[1], cv::NORM_INF) == 0, "Green changed in projection");
        for (int c = 0; c < 3; ++c) {
            check(cv::norm(im.weights[c], before.weights[c], cv::NORM_INF) == 0, "Coverage changed");
            check(cv::checkRange(im.planes[c]) &&
                      cv::norm(im.planes[c], cv::NORM_INF, im.weights[c] <= 1e-12f) == 0,
                  "Recentered an uncovered pixel");
        }
        const cv::Rect roi(int(32 * scale), int(32 * scale), int(32 * scale), int(32 * scale));
        const double error = cv::norm(im.planes[0](roi), im.planes[2](roi), cv::NORM_INF);
        const double original = cv::norm(before.planes[0](roi), before.planes[2](roi), cv::NORM_INF);
        check(error < original * .02 && error < .00005, "Neutral ramp has a periodic Bayer projection error");
    }
}

void testBayerGrid() {
    // A sharp neutral texture with a smooth color gradient and orthogonal
    // sampling artifacts. The ROI crosses internal strip boundaries.
    const cv::Size size(193, 163);
    const cv::Rect interior(8, 8, size.width - 16, size.height - 16);
    for (double scale : {1., 1.5, 2., 2.5, 3., 4.}) {
        Image im;
        for (int c = 0; c < 3; ++c) {
            im.planes.emplace_back(size, CV_32F);
            im.weights.emplace_back(size, CV_32F, cv::Scalar(c + 1));
        }
        cv::Mat red(size, CV_32F), blue(size, CV_32F);
        for (int y = 0; y < size.height; ++y)
            for (int x = 0; x < size.width; ++x) {
                const float g = (x + y) % 5 == 0 ? .1f : .5f;
                red.at<float>(y, x) = g * (.8f + .001f * x);
                blue.at<float>(y, x) = g * (.9f + .001f * y);
                im.planes[1].at<float>(y, x) = g;
                im.planes[0].at<float>(y, x) = red.at<float>(y, x) + g * .03 * std::cos(CV_PI * x / scale + .2);
                im.planes[2].at<float>(y, x) = blue.at<float>(y, x) + g * .03 * std::cos(CV_PI * y / scale - .4);
            }
        const auto green = im.planes[1].clone();
        suppressBayerGrid(im, scale, GridMode::On);
        check(cv::norm(im.planes[0](interior), red(interior), cv::NORM_INF) < 1e-6 &&
                  cv::norm(im.planes[2](interior), blue(interior), cv::NORM_INF) < 1e-6,
              "Periodic color remained or fine neutral detail changed");
        check(cv::norm(im.planes[1], green, cv::NORM_INF) == 0, "Green channel changed");
        for (int c = 0; c < 3; ++c)
            check(cv::countNonZero(im.weights[c] != c + 1) == 0, "Bayer coverage changed");

        im.weights[0].at<float>(30, 30) = 0;
        im.planes[0].at<float>(30, 30) = 0;
        im.planes[1].at<float>(60, 60) = 0;
        const auto b = im.planes[2].at<float>(60, 60);
        suppressBayerGrid(im, scale, GridMode::On);
        check(im.planes[0].at<float>(30, 30) == 0 && im.planes[2].at<float>(60, 60) == b &&
                  cv::checkRange(im.planes[0]) && cv::checkRange(im.planes[2]),
              "Invalid denominator or missing channel contaminated neighbors");

        im.planes[1].setTo(.5f);
        im.planes[0].setTo(.25f);
        im.planes[0].colRange(96, size.width).setTo(.625f);
        const auto edge = im.planes[0].clone();
        suppressBayerGrid(im, scale, GridMode::On);
        check(cv::norm(im.planes[0], edge, cv::NORM_INF) == 0, "Color leaked across a sharp edge");
    }
    Fixture f;
    auto plan = selectLunar(f.seq, f.alignment, f.settings);
    f.settings.recenterBayer = false;
    f.settings.gridMode = GridMode::Off;
    const auto original = projectLunar(f.seq, f.alignment, plan, f.settings, {});
    const auto off = project(f.seq, f.alignment, plan, f.settings, {});
    check(!off.gridSuppressed && !off.bayerRecentered, "Grid suppression cannot be disabled");
    for (int c = 0; c < 3; ++c)
        check(cv::norm(off.planes[c], original.planes[c], cv::NORM_INF) == 0,
              "Disabling suppression changed the original projection");
}

void testBayerChecker() {
    // Both green sites share a diagonal lattice. A common brightness error
    // survives a perfect R/G and B/G correction, even on a neutral target.
    const cv::Size size(193, 333);
    const cv::Rect roi(16, 16, size.width - 32, size.height - 32);
    for (double scale : {1., 1.5, 2., 2.5, 3., 4.}) {
        Image im;
        cv::Mat1f signal(size), input(size);
        for (int y = 0; y < size.height; ++y)
            for (int x = 0; x < size.width; ++x) {
                const double wx = CV_PI * x / scale, wy = CV_PI * y / scale;
                // Fine horizontal and vertical structure must survive, even
                // at the same frequency as either axis of the checkerboard.
                signal(y, x) = float(.5 + .012 * std::sin(wx + .9) + .009 * std::cos(wy));
                input(y, x) = signal(y, x) + float(.002 * std::cos(wx + .3) * std::cos(wy + .5));
            }
        const float ratios[] = {.8f, 1.f, 1.2f};
        for (float gain : ratios) {
            im.planes.emplace_back(input * gain);
            im.weights.emplace_back(size, CV_32F, cv::Scalar(1));
        }
        suppressBayerGrid(im, scale, GridMode::On);
        for (int c = 0; c < 3; ++c)
            check(cv::norm(im.planes[c](roi), signal(roi) * ratios[c], cv::NORM_INF) < 2e-6,
                  "Achromatic Bayer checker remained or a genuine line was attenuated");

        for (int c = 0; c < 3; ++c)
            im.planes[c] = input * ratios[c];
        im.weights[1].at<float>(130, 86) = 0;
        im.planes[1].at<float>(130, 86) = 0;
        suppressBayerGrid(im, scale, GridMode::On);
        check(im.planes[1].at<float>(130, 86) == 0 && im.planes[1].at<float>(130, 87) == input(130, 87),
              "Uneven coverage leaked into brightness correction");
    }
}

void testAutomaticGrid(double scale) {
    const int step = int(16 * scale);
    const cv::Size size(step * 8, step * 4);
    const cv::Rect left(step, step, step * 2, step * 2), right(step * 6, step, step, step);
    for (int kind = 0; kind < 7; ++kind) {
        Image im;
        cv::RNG rng(789);
        for (int c = 0; c < 3; ++c) {
            im.planes.emplace_back(size, CV_32F);
            im.weights.emplace_back(size, CV_32F, cv::Scalar(1));
        }
        cv::Mat1f ref(size);
        for (int y = 0; y < size.height; ++y) {
            for (int x = 0; x < size.width; ++x) {
                const double u = CV_PI * x / scale, v = CV_PI * y / scale;
                // True axial texture at precisely the sensor frequency.
                const float g = float(.35 + .009 * std::sin(u + .9) + .007 * std::cos(v) + .0001 * x);
                ref(y, x) = g;
                const bool active = x < step * 4;
                const bool checker = active && (kind == 2 || kind == 3);
                const bool color =
                    (active && (kind == 1 || kind == 3 || kind == 5)) || (kind == 4 && x < step && y < step);
                const float value = g + (checker ? float(.002 * std::cos(u + .2) * std::cos(v - .3)) : 0.f);
                for (int c = 0; c < 3; ++c) {
                    float z = value;
                    if (color && c == 0)
                        z *= float(1 + .02 * std::cos(u + .2));
                    // A single color edge spans adjacent tiles without a recurring grid.
                    if (kind == 6 && c == 0 && x >= step * 2 + step / 2)
                        z *= 1.06f;
                    if (kind == 0)
                        z += rng.uniform(-.0009f, .0009f);
                    im.planes[c].at<float>(y, x) = z;
                }
            }
        }
        if (kind == 5)
            im.weights[2].setTo(0);
        auto original = im.planes[0].clone(), green = im.planes[1].clone();
        suppressBayerGrid(im, scale, GridMode::Auto);
        const bool color = kind == 1 || kind == 3, checker = kind == 2 || kind == 3;
        if (im.colorGrid != color || im.checkerGrid != checker)
            std::cerr << "Grid scale " << scale << " case " << kind << " tiles " << im.colorTiles << " / "
                      << im.checkerTiles << '\n';
        check(im.colorGrid == color && im.checkerGrid == checker && im.gridSuppressed == (color || checker),
              "Wrong automatic Bayer grid decision");
        check(cv::norm(original(right), im.planes[0](right), cv::NORM_INF) == 0,
              "A local detection touched a remote tile");
        if (!checker)
            check(cv::norm(green, im.planes[1], cv::NORM_INF) == 0, "Color filtering changed green");
        if (color || checker)
            check(cv::norm(im.planes[0](left), ref(left), cv::NORM_INF) < 3.e-6,
                  "Detected grid was not removed or real lines were lost");
        else
            check(cv::norm(original, im.planes[0], cv::NORM_INF) == 0,
                  "Weak evidence changed unfiltered data");
    }
}

void testAbortAndDimensions() {
    Fixture f;
    check(automaticOutputSize({128, 126}, 2.5) == cv::Size(320, 314), "Odd output height");
    check(automaticOutputSize({16, 32}, 1.5) == cv::Size(64, 64), "Minimum output size");
    check(retainedFrameCount(15, .70) == 10 && retainedFrameCount(15, 70 * .01) == 10 &&
              retainedFrameCount(25, .70) == 18 && retainedFrameCount(0, .9) == 0 &&
              retainedFrameCount(1000, .543) == 543,
          "Keep fractions must round consistently without losing fractional CLI precision");
    std::vector<int> indices{0, 1, 2, 3};
    f.alignment.scores = {12., 11., 11., 10.};
    retainTopFrames(indices, f.seq, &f.alignment, .5);
    check(indices == std::vector<int>{2, 0}, "Compact cutoff ties and summation order");
    auto plan = selectLunar(f.seq, f.alignment, f.settings);
    bool stopped = false;
    struct Cancelled {};
    try {
        projectLunar(f.seq, f.alignment, plan, f.settings, [](int, const QString &) { throw Cancelled{}; });
    } catch (const Cancelled &) {
        stopped = true;
    }
    check(stopped, "Cancellation observer was ignored");
    f.settings.outputSize = {std::numeric_limits<int>::max(), std::numeric_limits<int>::max()};
    bool refused = false;
    try {
        projectLunar(f.seq, f.alignment, plan, f.settings, {});
    } catch (const std::length_error &) {
        refused = true;
    }
    check(refused, "Unrepresentable output reached allocation");
}

void testFitPriority() {
    Fixture f;
    auto &ap = f.alignment.aps.front();
    ap.textured = true;
    ap.fittedFrames = {0, 1, 2, 5, 6}; // Frame 5 has since been excluded.
    ap.valid[2] = 0;
    ap.scores = {5., 4., 6., 100., 90., 120., 3., 80., 70.};
    auto selected = [&](double fraction) {
        f.settings.keep = fraction;
        auto plan = selectLunar(f.seq, f.alignment, f.settings);
        std::vector<int> indices;
        for (auto &window : plan.patches.front().windows)
            indices.push_back(window.frame);
        return indices;
    };
    for (const char *pattern : {"GRBG", ""}) {
        f.settings.pattern = pattern;
        check(selected(.29) == std::vector<int>{0, 1}, "A failed fit displaced a reliable fit");
        check(selected(.43) == std::vector<int>{0, 1, 6}, "Phase coverage overrode fit priority");
        // With Bayer, frame 4 supplies a missing phase within 10% of the cutoff.
        check(selected(.57) == std::vector<int>{0, 1, *pattern ? 4 : 3, 6},
              "Fallback lost a fit or ignored the phases of the retained frames");
        check(selected(1.) == std::vector<int>{0, 1, 3, 4, 6, 7, 8}, "Full depth must keep all valid frames");
    }
}

void testBorrowedPhase() {
    Fixture f;
    f.settings.keep = .75;
    f.settings.pattern = "GRBG";
    f.settings.correctColor = false;
    auto &ap = f.alignment.aps[0];
    ap.textured = true;
    ap.support = {1, 2};
    ap.fittedFrames = {0, 1};
    ap.scores = {102., 101., 100., 99.};
    ap.valid = {1, 1, 1, 1, 0, 0, 0, 0, 0};
    for (int k = 0; k < 4; ++k) {
        ap.shifts[k] = {};
        f.alignment.shifts[k] = f.seq.frames[k].origin + Point(k == 3 ? 8.5 : 8., 6.);
    }
    for (int i : {1, 2}) {
        auto &p = f.alignment.aps[i];
        p.fittedFrames = {0, 1, 2, 3};
        p.shifts[2] = Point(.5, 0);
        p.shifts[3] = Point(-.5, 0);
    }
    auto plan = selectLunar(f.seq, f.alignment, f.settings);
    const auto &windows = plan.patches[0].windows;
    check(windows.size() == 3 && windows[2].frame == 2 && windows[2].borrowed &&
              windows[2].center.x == ap.center.x + .5,
          "Phase diversity must use the corrected fallback centers");
}

void testGridCache() {
    Fixture f;
    auto &s = f.settings;
    s.outputSize = {64, 64};
    s.gridCacheBytes = 64 * 64 * 3 * sizeof(float);
    s.gridMode = GridMode::Off;
    const auto plan = select(f.seq, f.alignment, s);
    auto plain = project(f.seq, f.alignment, plan, s);
    check(plain.unfiltered.size() == 3, "Grid source not retained at budget boundary");
    for (auto mode : {GridMode::On, GridMode::Auto, GridMode::Off}) {
        s.gridMode = mode;
        s.gridCacheBytes = 0;
        auto expected = project(f.seq, f.alignment, plan, s);
        auto next = reprocessGrid(plain, s);
        check(expected.unfiltered.empty() && expected.gridSuppressed == next.gridSuppressed &&
                  next.fwhm == expected.fwhm, "Incorrect cache fallback, detection or PSF");
        for (int c = 0; c < 3; ++c)
            check(next.weights[c].data == plain.weights[c].data &&
                      cv::norm(next.planes[c], expected.planes[c], cv::NORM_INF) == 0,
                  "Cached grid switch changed weights or accumulated prior filtering");
        plain = std::move(next);
    }
}

void testAliasedGrid() {
    for (bool vertical : {false, true}) {
        Image im;
        for (int c = 0; c < 3; ++c) {
            im.planes.emplace_back(256, 256, CV_32F, cv::Scalar(.4));
            im.weights.emplace_back(256, 256, CV_32F, cv::Scalar(1));
        }
        for (int y = 0; y < 256; ++y)
            for (int x = 0; x < 256; ++x)
                im.planes[0].at<float>(y, x) *= float(1 + .02 * std::cos(3 * CV_PI * (vertical ? y : x) / 4));
        auto original = im.planes[0].clone();
        suppressBayerGrid(im, 4, GridMode::Auto);
        check(im.gridTiles == 16 && !im.gridSuppressed && cv::norm(original, im.planes[0], cv::NORM_INF) == 0,
              "4x detection aliased non-grid color detail onto the Bayer frequency");
    }
}

void testNeighborFallback() {
    Fixture f;
    f.settings.keep = 1;
    auto &ap = f.alignment.aps[0];
    ap.textured = true;
    ap.support = {1, 2};
    ap.fittedFrames = {0, 2};
    ap.shifts[1] = ap.shifts[3] = ap.shifts[4] = {};
    for (int i : {1, 2}) {
        auto &p = f.alignment.aps[i];
        p.fittedFrames = {0, 1, 2, 3};
        p.shifts[1] = Point(.4 + .1 * i, -.3);
        p.shifts[3] = Point(2 * i - 3, 0);
        p.shifts[4] = Point(.4, -.3); // not measured
    }
    const auto plan = selectLunar(f.seq, f.alignment, f.settings);
    for (const auto &w : plan.patches[0].windows) {
        const int k = w.frame;
        if (k > 4)
            continue;
        const Point expected = f.alignment.shifts[k] - f.seq.frames[k].origin - Point(8, 6) + ap.center +
                               (k == 1 ? Point(.55, -.3) : ap.shifts[k]);
        check(w.borrowed == (k == 1) && cv::norm(w.center - expected) < 1.e-10,
              "Fallback overrode a direct fit or trusted an inconsistent neighbor");
    }
}

void testInteriorSkyBudget() {
    Sequence seq;
    seq.sensor = {32, 32};
    Alignment al;
    al.apSize = 8;
    AP sky;
    sky.center = {12, 16};
    sky.sky = true;
    for (int i = 0; i < 86; ++i) {
        Frame frame;
        frame.raw = cv::Mat::zeros(seq.sensor, CV_16U);
        seq.frames.push_back(frame);
        al.shifts.emplace_back(16, 16);
        sky.shifts.emplace_back();
        sky.valid.push_back(true);
        sky.scores.push_back(1.);
    }
    AP neighbor = sky;
    neighbor.center.x += 4;
    neighbor.sky = false;
    al.aps = {sky, neighbor};
    Settings s;
    s.keep = .91;
    for (const auto *pattern : {"RGGB", ""}) {
        s.pattern = pattern;
        const auto plan = selectLunar(seq, al, s);
        for (const auto &patch : plan.patches)
            check(patch.windows.size() == 78, "Sky and adjacent APs must both use the requested frame count");
    }
}

void testTrackedRotation() {
    // The reference frame and the middle of the selected interval need not coincide.
    Fixture f;
    f.settings.keep = 1.;
    f.settings.rotationRate = 12.;
    f.settings.epochOffset = 7.;
    f.alignment.reference = 2;
    auto &ap = f.alignment.aps[0];
    auto &sky = f.alignment.aps[1];
    auto &other = f.alignment.aps[2];
    ap.textured = other.textured = true;
    ap.fittedFrames = {0, 2, 3, 7};
    other.fittedFrames = {1, 2, 4};
    sky.neighbors = {{0, .25}, {2, .75}};
    const Point crop(8, 6);
    auto motion = [&](const AP &source, int k) {
        if (std::find(source.fittedFrames.begin(), source.fittedFrames.end(), k) == source.fittedFrames.end())
            return Point{};
        auto rotate = [&](int i) {
            const double r = (f.seq.frames[i].seconds - f.seq.frames[2].seconds) * .2 * CV_PI / 180.;
            auto p = source.center - crop;
            return Point(std::cos(r) * p.x - std::sin(r) * p.y, std::sin(r) * p.x + std::cos(r) * p.y);
        };
        Point mean;
        for (int i : source.fittedFrames)
            mean += rotate(i);
        return rotate(k) - mean / double(source.fittedFrames.size());
    };
    const Point seeing(.13, -.28);
    for (int k = 0; k < int(f.seq.frames.size()); ++k) {
        ap.shifts[k] = seeing + motion(ap, k);
        other.shifts[k] = seeing + motion(other, k);
        sky.shifts[k] = ap.shifts[k] * .25 + other.shifts[k] * .75;
    }
    f.seq.frames[7].included = false; // Excluded after fitting: must still enter the original fit mean.
    const auto plan = selectLunar(f.seq, f.alignment, f.settings);
    for (const auto &patch : plan.patches) {
        check(!patch.windows.empty(), "Missing rotation test patch");
        for (const auto &w : patch.windows) {
            const auto &frame = f.seq.frames[w.frame];
            Point expected = f.alignment.shifts[w.frame] - frame.origin + patch.offset + seeing;
            check(cv::norm(w.center - expected) < 1.e-10, "Local motion or interpolated AP rotation lost");
        }
    }
}

void testTapOrder() {
    // The -1 tap must precede both zero taps, with ties kept in sensor order.
    // At +2^24 adding 1 rounds away, but at -2^24 it is exact. Both signs are
    // needed to catch a reversed tap order and a reversed tie independently.
    const std::vector<double> coords{0., 0., 1.}, single{0.};
    for (float large : {16777216.f, -16777216.f}) {
        const cv::Mat samples(cv::Matx13f{large, 1.f, -large});
        for (bool vertical : {false, true}) {
            cv::Mat values = samples;
            if (vertical)
                values = samples.t();
            cv::Mat1f sum(1, 1, 0.f), weight(1, 1, 0.f);
            splat(sum, weight, values, {}, vertical ? single : coords, vertical ? coords : single, false, 1,
                  0, "square", 3, 1, 1);
            check(sum(0, 0) == 1.f && weight(0, 0) == 3.f, "Overlapping taps changed accumulation order");
        }
    }
}

void testRotatedGaussianOrder() {
    // Rows 255 and 256 overlap across the original 65536-sample batch boundary.
    // A half-pixel Y offset makes the rounded row change as X crosses zero.
    constexpr int cols = 256, rows = 260;
    constexpr double fw = .713;
    std::vector<double> xs(cols), ys(rows);
    cv::Mat1d values(rows, cols);
    cv::Mat1f weights(rows, cols);
    for (int x = 0; x < cols; ++x)
        xs[x] = (x - 128) * 4. + .25;
    for (int y = 0; y < rows; ++y) {
        ys[y] = (y - 256) * 4. + .5;
        for (int x = 0; x < cols; ++x) {
            values(y, x) = (x * 23 + y * 13) % 101 + .237;
            weights(y, x) = float((x + 7 * y) % 17) / 17.f;
        }
    }
    for (double angle : {-.0027, .0027, .31}) {
        if (angle == .31)
            xs[128] = xs[127]; // Equal centers must retain sensor order.
        const double c = std::cos(angle), s = std::sin(angle);
        cv::Mat1f sum(32, 40, .123f), den(32, 40, .37f);
        cv::Mat1f expected = sum.clone(), coverage = den.clone();
        check(splat(sum, den, values, weights, xs, ys, true, c, s, "gaussian", .5, 2., fw),
              "Rotated Gaussian missed the canvas");
        // Scalar reference in the original batch, dy, dx, sensor order for sigma = 1.
        for (int start = 0; start < rows; start += 256)
            for (int dy = -3; dy <= 3; ++dy)
                for (int dx = -3; dx <= 3; ++dx)
                    for (int i = start; i < std::min(start + 256, rows); ++i)
                        for (int j = 0; j < cols; ++j) {
                            const double x = c * xs[j] - s * ys[i] + .5 * sum.cols;
                            const double y = s * xs[j] + c * ys[i] + .5 * sum.rows;
                            const int u = int(std::floor(x + .5)) + dx, v = int(std::floor(y + .5)) + dy;
                            if (u < 0 || u >= sum.cols || v < 0 || v >= sum.rows ||
                                std::abs(u - x) > 2.5 || std::abs(v - y) > 2.5)
                                continue;
                            const double w = weights(i, j) * float(fw);
                            const double k = std::exp(-(u - x) * (u - x) * .5) *
                                             std::exp(-(v - y) * (v - y) * .5);
                            expected(v, u) = float(expected(v, u) + k * (values(i, j) * w));
                            coverage(v, u) = float(coverage(v, u) + k * w);
                        }
        check(cv::norm(sum, expected, cv::NORM_INF) == 0 && cv::norm(den, coverage, cv::NORM_INF) == 0,
              "Rotated Gaussian changed sample or weight accumulation");
    }
}

void testNativeSampleConversion() {
    // Include signed FITS, 32-bit values beyond exact float integer precision,
    // fractional scaled FITS and interleaved decoded RGB. Use non-contiguous ROIs.
    struct Input {
        int type;
        double scale, offset;
    };
    const int initial = cv::getNumThreads();
    for (auto input : {Input{CV_16U, 251., 37.}, Input{CV_16S, 249., -31000.},
                       Input{CV_32S, 1234567., -123456789.}, Input{CV_32F, .731, -23.45},
                       Input{CV_64F, .731, -23.45}, Input{CV_16UC3, 201., 29.}}) {
        Fixture f;
        f.settings.scale = 2.5;
        if (CV_MAT_CN(input.type) == 3)
            f.settings.pattern.clear();
        for (auto &frame : f.seq.frames) {
            cv::Mat padded(frame.raw.rows + 1, frame.raw.cols + 2, input.type);
            auto roi = padded(cv::Rect(1, 1, frame.raw.cols, frame.raw.rows));
            if (roi.channels() == 3) {
                cv::Mat rgb;
                cv::merge(std::vector<cv::Mat>{frame.raw, frame.raw / 2, 255 - frame.raw}, rgb);
                frame.raw = rgb;
            }
            frame.raw.convertTo(roi, roi.depth(), input.scale, input.offset);
            frame.raw = roi;
        }
        for (double angle : {0., 13.}) {
            f.settings.epochOffset = angle;
            const auto plan = selectLunar(f.seq, f.alignment, f.settings);
            auto converted = f.seq;
            for (auto &frame : converted.frames)
                frame.raw.convertTo(frame.raw, angle == 0 ? CV_32F : CV_64F);
            cv::setNumThreads(1);
            const auto reference = projectLunar(converted, f.alignment, plan, f.settings, {});
            cv::setNumThreads(4);
            const auto actual = projectLunar(f.seq, f.alignment, plan, f.settings, {});
            for (int c = 0; c < 3; ++c) {
                check(cv::norm(actual.planes[c], reference.planes[c], cv::NORM_INF) == 0,
                      "Site conversion changed normalized samples");
                check(cv::norm(actual.weights[c], reference.weights[c], cv::NORM_INF) == 0,
                      "Site conversion changed coverage");
            }
        }
    }
    cv::setNumThreads(initial);
}

void testParallelPasses() {
    Fixture f;
    const cv::Point2d growth(7 * 16, 5 * 12);
    f.seq.sensor += cv::Size(int(growth.x), int(growth.y));
    for (auto &frame : f.seq.frames)
        frame.raw = cv::repeat(frame.raw, 6, 8);
    for (auto &shift : f.alignment.shifts)
        shift += growth * .5;
    const auto seed = std::move(f.alignment.aps);
    f.alignment.aps.clear();
    for (int y = 0; y < 6; ++y)
        for (int x = 0; x < 8; ++x)
            for (auto ap : seed) {
                ap.center += Point(16 * x, 12 * y);
                f.alignment.aps.push_back(std::move(ap));
            }
    const int defaultThreads = cv::getNumThreads();
    for (double scale : {2., 2.5, 3.}) {
        f.settings.scale = scale;
        f.settings.epochOffset = scale == 2.5 ? 0. : 19.;
        f.settings.kernel = scale == 3 ? "square" : "gaussian";
        const auto plan = selectLunar(f.seq, f.alignment, f.settings);
        cv::setNumThreads(1);
        const auto ordered = projectLunar(f.seq, f.alignment, plan, f.settings, {});
        cv::setNumThreads(4);
        const auto parallel = projectLunar(f.seq, f.alignment, plan, f.settings, {});
        check(parallel.bayerRecentered == (f.settings.kernel == "gaussian"), "Unexpected kernel correction");
        check(parallel.used == ordered.used, "Parallel projection counted different frames");
        for (int c = 0; c < 3; ++c) {
            check(cv::norm(parallel.planes[c], ordered.planes[c], cv::NORM_INF) == 0, "Parallel RGB drift");
            check(cv::norm(parallel.weights[c], ordered.weights[c], cv::NORM_INF) == 0, "Parallel weight drift");
        }
    }
    cv::setNumThreads(defaultThreads);
}
} // namespace

int main() {
    try {
        // Python run_drizzle on these same raw frames and shifts. Include clipped
        // CFA windows, local weights, differential magnification and two subpixel scales.
        testReferenceResult({"gaussian",
                             0,
                             2,
                             {1, 2, 4, 7, 8},
                             {286.69320858, 296.0866068, 281.28705133},
                             {430.46814954, 865.42739870, 434.26973753},
                             {.385532945, .379911602, .422650397},
                             {2.24902844, 3.41394496, 1.90857852}});
        testReferenceResult({"square",
                             13,
                             1.5,
                             {2, 4, 6, 7, 8},
                             {134.19171106, 149.23318770, 130.20042892},
                             {39.00704168, 78.02795784, 38.79608415},
                             {.571169019, .531014681, .587711096},
                             {.258237988, .099813804, .023018705}});
        testReferenceResult({"gaussian",
                             -17,
                             1.5,
                             {0, 4, 6, 7, 8},
                             {166.77078507, 181.12713382, 166.95156441},
                             {225.66669755, 453.83424205, 226.32877450},
                             {.529722571, .507557034, .544128597},
                             {.262032151, 1.087585568, .903742373}});
        testMonoAndDecodedRGB();
        for (const auto *pattern : {"GRBG", "GBRG", "RGGB", "BGGR"})
            testBayerRamp(false, pattern);
        testBayerRamp(true);
        for (double scale : {1., 1.5, 2., 2.5, 3., 4.})
            testAutomaticGrid(scale);
        testBayerGrid();
        testBayerChecker();
        testAbortAndDimensions();
        testInteriorSkyBudget();
        testFitPriority();
        testNeighborFallback();
        testBorrowedPhase();
        testAliasedGrid();
        testGridCache();
        testTrackedRotation();
        testTapOrder();
        testRotatedGaussianOrder();
        testNativeSampleConversion();
        testParallelPasses();
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
