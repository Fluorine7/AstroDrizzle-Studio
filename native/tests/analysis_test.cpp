#include "analysis.hpp"
#include "splat.hpp"
#include <atomic>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <thread>

using namespace astro;
static void require(bool ok, const char *description) {
    if (!ok)
        throw std::runtime_error(description);
}
static void checkEdges() {
    Settings s;
    s.mode = Mode::Lunar;
    s.kernelWidth = .70;
    for (double sigma : {.8, 1.8, 2.7}) {
        cv::Mat1f plane(160, 192), weight(160, 192, 1.f);
        for (int y = 0; y < plane.rows; y++)
            for (int x = 0; x < plane.cols; x++)
                plane(y, x) = float(.03 + .36 * (1 + std::erf((55 - std::hypot(x - 96.4, y - 79.2)) /
                                                              (std::sqrt(2.) * sigma))));
        Image image;
        image.planes = {plane};
        image.weights = {weight};
        measurePsf(image, s);
        if (sigma == .8)
            require(image.fwhmMethod == "theoretical",
                    "Too narrow a limb must report the theoretical floor");
        else
            require(image.fwhmMethod == "edge_esf" && std::abs(image.fwhm - 2.35482 * sigma) < .25,
                    "Incorrect limb FWHM");
        if (sigma == 2.7) {
            for (int y = 0; y < plane.rows; y++)
                for (int x = 0; x < plane.cols; x++)
                    weight(y, x) = float(plane(y, x) > .4);
            measurePsf(image, s);
            require(image.fwhmMethod == "theoretical",
                    "Zero coverage must not be mistaken for a true limb");
        }
    }
}
static void checkStars() {
    Settings s;
    s.mode = Mode::Planet;
    cv::Mat1f star(128, 128);
    for (int y = 0; y < 128; y++)
        for (int x = 0; x < 128; x++)
            star(y, x) = float(
                .05 + .7 * std::exp(-.5 * (std::pow((x - 64.08) / 2, 2) + std::pow((y - 64.3) / 1.65, 2))));
    Image im;
    im.planes = {star};
    measurePsf(im, s);
    require(im.fwhmMethod == "point_source" && std::abs(im.fwhm - 2.35482 * std::sqrt(3.3)) < .001,
            "Incorrect elliptical star fit");
}
static void checkRotation() {
    Settings s;
    s.mode = Mode::Lunar;
    s.pattern.clear();
    Sequence seq;
    seq.sensor = {128, 128};
    Alignment a;
    for (int i = 0; i < 24; i++) {
        Frame frame;
        frame.seconds = 60 * i / 23.;
        double angle = 12. * frame.seconds / 60. * std::acos(-1.) / 180, c = std::cos(angle),
               sn = std::sin(angle);
        cv::Mat1f plane(128, 128);
        for (int y = 0; y < 128; y++)
            for (int x = 0; x < 128; x++) {
                double u = c * (x - 64) + sn * (y - 64), v = -sn * (x - 64) + c * (y - 64);
                plane(y, x) =
                    float(.12 + .52 * std::exp(-(std::pow(u - 24, 2) + std::pow(v - 12, 2)) / 72) +
                          .72 * std::exp(-(std::pow(u + 19, 2) / 36 + std::pow(v - 16, 2) / 49) / 2) +
                          .31 * std::exp(-(std::pow(u + 11, 2) / 49 + std::pow(v + 17, 2) / 25) / 2));
            }
        frame.raw = plane;
        seq.frames.push_back(frame);
        a.shifts.emplace_back(64, 64);
        a.alphas.push_back(1.);
    }
    auto estimate = estimateRotation(seq, a, s);
    require(estimate.usable && std::abs(estimate.rate - 12) < .15, "Extended field rotation search failed");
    require(std::abs(altAzRate(30, 45, 0) - .25068 * std::sqrt(1.5)) < 1.e-9,
            "Wrong field rotation formula");
}
static void checkRecommendations() {
    Sequence seq;
    Alignment a;
    Settings s;
    s.mode = Mode::Transit;
    s.keep = 1;
    cv::Mat1b raw(64, 64, uchar(42));
    for (int k = 0; k < 16; k++) {
        Frame frame;
        frame.raw = raw;
        seq.frames.push_back(frame);
        a.shifts.emplace_back(32 + ((k / 4) - 1.5) * .28, 32 + ((k % 4) - 1.5) * .28);
        a.scores.push_back(k == 15 ? -3 : 1. - 1.4 * k / 15);
    }
    auto advice = recommendKernel(seq, a, s);
    require(advice.width == .60 && std::abs(advice.cv - .19997585427503864) < 1e-8,
            "Transit coverage regressed");
    s.mode = Mode::Planet;
    advice = recommendKernel(seq, a, s);
    require(advice.width == .70 && std::abs(advice.minRelative - .8386203123516529) < 1e-8,
            "Planet coverage regressed");
    s.mode = Mode::Transit;
    auto keep = recommendKeep(seq, a, s);
    require(keep.percent >= 50 && keep.percent < 100, "Severe blur should be excluded");
}
static void checkLocalPhaseCoverage() {
    Sequence seq;
    seq.sensor = {224, 128};
    Alignment a;
    a.apSize = 48;
    Settings s;
    s.mode = Mode::Lunar;
    s.keep = .5;
    cv::Mat1f frame(128, 224, .4f);
    for (int k = 0; k < 32; k++) {
        Frame f;
        f.raw = frame;
        seq.frames.push_back(f);
        Point offset = k < 16 ? Point(-1 + .5 * (k / 4), -1 + .5 * (k % 4)) : Point();
        a.shifts.push_back(Point(112, 64) + offset);
        a.alphas.push_back(1.);
    }
    for (int m = 0; m < 2; m++) {
        AP ap;
        ap.center = m ? Point(24, 64) : Point(112, 64);
        ap.textured = true;
        for (int k = 0; k < 32; k++) {
            ap.valid.push_back(1);
            ap.shifts.emplace_back();
            ap.scores.push_back(m ? (k < 16 ? .5 : 1.) : (k < 16 ? 1. : .95));
        }
        a.aps.push_back(ap);
    }
    auto full = recommendKernel(seq, a, s);
    s.outputSize = {64, 64};
    auto cropped = recommendKernel(seq, a, s);
    require(full.width > cropped.width && cropped.width == .35,
            "APs outside output must not widen the recommended kernel");
    // A sky AP outside the advice sample still occupies a slot in the alignment.
    a.aps.insert(a.aps.begin(), AP{});
    a.aps[0].sky = true;
    a.aps[1].support = {0, 2};
    auto keep = recommendKeep(seq, a, s);
    require(keep.percent >= 5 && keep.percent <= 100 && keep.frames > 0, "Invalid local keep selection");
}
static void checkTransformedAP() {
    struct Case {
        std::string kernel;
        double rate, magnification, expected;
        bool holes;
    };
    for (auto test : {Case{"square", 1., 1., 1.50, true}, Case{"gaussian", 5., 1., .45, false},
                      Case{"gaussian", 0., 1.006, .70, false}}) {
        Settings s;
        s.mode = Mode::Lunar;
        s.kernel = test.kernel;
        s.keep = 1;
        s.rotationRate = test.rate;
        Sequence seq;
        seq.sensor = {192, 192};
        Alignment a;
        a.apSize = 128;
        a.colorScale = {test.magnification, 1., 2 - test.magnification};
        cv::Mat1f frame(192, 192, .4f);
        AP ap;
        ap.center = {96, 96};
        ap.textured = true;
        for (int k = 0; k < 40; k++) {
            Frame f;
            f.seconds = 120. * k / 39.;
            f.raw = frame;
            seq.frames.push_back(f);
            double angle = -test.rate * (f.seconds - 60.) / 60 * std::acos(-1.) / 180, co = std::cos(angle),
                   si = std::sin(angle);
            a.shifts.emplace_back(96 + 39 - co * 39 - si * 51, 96 + 51 + si * 39 - co * 51);
            ap.valid.push_back(1);
            ap.scores.push_back(1 + 2 * k);
            ap.shifts.emplace_back();
        }
        a.aps.assign(5, ap);
        const int initial = cv::getNumThreads();
        cv::setNumThreads(1);
        const auto serial = recommendKernel(seq, a, s);
        cv::setNumThreads(4);
        const auto advice = recommendKernel(seq, a, s);
        cv::setNumThreads(initial);
        require(serial.width == advice.width && serial.cv == advice.cv &&
                    serial.minRelative == advice.minRelative,
                "Thread count changed transformed AP coverage");
        require(advice.width == test.expected && (advice.minRelative == 0) == test.holes,
                "Incorrect transformed CFA lattice coverage");
    }
}
static void checkSquareCoverage() {
    Settings s;
    s.kernel = "square";
    s.scale = 3;
    s.keep = 1;
    s.epochOffset = 90;
    Sequence seq;
    seq.sensor = {128, 128};
    Frame f;
    f.raw = cv::Mat1f(128, 128, .4f);
    seq.frames.push_back(f);
    Alignment a;
    a.apSize = 64;
    a.shifts.emplace_back(64, 64);
    a.alphas.push_back(1.);
    a.colorOffset = {Point(.5, .5), Point{}, Point(-.5, -.5)};
    AP ap;
    ap.center = {64, 64};
    ap.textured = true;
    ap.valid.push_back(1);
    ap.scores.push_back(1.);
    ap.shifts.emplace_back();
    a.aps.push_back(ap);
    auto advice = recommendKernel(seq, a, s);
    require(advice.width == 1.50 && advice.minRelative == 0 && advice.reason.contains("检出空洞") &&
                !advice.reason.contains("覆盖通过"),
            "Green-only holes at maximum square width must be reported");
    s.kernelWidth = advice.width;
    auto image = projectLunar(seq, a, selectLunar(seq, a, s), s, {});
    const cv::Rect center(128, 128, 128, 128);
    require(cv::countNonZero(image.weights[0](center)) == center.area() &&
                cv::countNonZero(image.weights[1](center)) < center.area() &&
                cv::countNonZero(image.weights[2](center)) == center.area(),
            "Expected actual holes in green only");
    s.epochOffset = 0;
    s.correctColor = false;
    advice = recommendKernel(seq, a, s);
    require(advice.minRelative == 0 && advice.reason.contains("检出空洞") &&
                advice.reason.contains("降低倍率"),
            "Unrotated undersampled Bayer data must produce an actionable warning");

    // A subpixel grid covers the whole interior. A tiny non-periodic scale
    // perturbation forces a full scan for comparison with the repeating lattice.
    {
        auto shifted = seq;
        auto registration = a;
        auto &p = registration.aps.front();
        for (int i = 1; i < 16; ++i) {
            shifted.frames.push_back(f);
            registration.shifts.emplace_back(64 + .5 * (i % 4), 64 + .5 * (i / 4));
            registration.alphas.push_back(1.);
            p.valid.push_back(1);
            p.scores.push_back(1.);
            p.shifts.emplace_back();
        }
        auto opt = s;
        for (double scale : {2., 2.5, 3.}) {
            opt.scale = scale;
            const auto fast = recommendKernel(shifted, registration, opt);
            opt.scale = scale + 1e-9;
            const auto full = recommendKernel(shifted, registration, opt);
            require(fast.width == full.width && fast.reason.contains("覆盖通过") &&
                        full.reason.contains("覆盖通过"),
                    "Skipping repeated CFA columns changed the coverage decision");
        }
    }

    // Each green site alone misses alternate columns. Their union covers every pixel.
    s.epochOffset = 90;
    s.correctColor = true;
    s.outputSize = {64, 64};
    a.shifts[0] = {64, 64.5};
    a.colorOffset = {Point(.5, 0), Point{}, Point(-.5, 0)};
    advice = recommendKernel(seq, a, s);
    require(advice.reason.contains("覆盖通过"), "The two green CFA sites must count jointly");

    // The second frame fills the green gaps. Give the first eight APs distinct
    // phases and let only the AP in the next parallel batch lose this frame.
    seq.frames.push_back(f);
    a.shifts = {Point(64, 64), Point(65, 64)};
    a.alphas.push_back(1.);
    a.colorOffset = {Point(.5, .5), Point{}, Point(-.5, -.5)};
    a.aps.clear();
    ap.valid.push_back(1);
    ap.shifts.emplace_back();
    ap.scores.push_back(1.);
    for (int i = 0; i < 9; ++i) {
        ap.center = Point(48 + 16 * (i % 3), 48 + 16 * (i / 3));
        ap.shifts[1] = Point(.01 * i, 0);
        a.aps.push_back(ap);
    }
    const int initial = cv::getNumThreads();
    cv::setNumThreads(4);
    require(recommendKernel(seq, a, s).reason.contains("覆盖通过"), "Control APs must have full coverage");
    a.aps.back().valid[1] = 0;
    const auto parallel = recommendKernel(seq, a, s);
    cv::setNumThreads(1);
    const auto serial = recommendKernel(seq, a, s);
    require(parallel.reason.contains("检出空洞") && parallel.reason == serial.reason &&
                parallel.cv == serial.cv && parallel.minRelative == serial.minRelative,
            "The last AP alone must be able to fail parallel and serial coverage");

    cv::setNumThreads(4);
    const auto caller = std::this_thread::get_id();
    std::atomic<bool> verifying{false}, wrongThread{false};
    std::atomic<int> polls{0};
    s.cancelled = [&] { return verifying.load() && ++polls >= 12; };
    bool cancelled = false;
    try {
        recommendKernel(seq, a, s, [&](int percent, const QString &) {
            if (std::this_thread::get_id() != caller)
                wrongThread = true;
            if (percent == 85)
                verifying = true;
        });
    } catch (const std::runtime_error &error) {
        cancelled = QString::fromUtf8(error.what()).contains("取消");
    }
    cv::setNumThreads(initial);
    require(cancelled && !wrongThread.load(), "Coverage workers must poll cancellation without UI callbacks");
}
int main() {
    try {
        checkEdges();
        checkStars();
        checkRotation();
        checkRecommendations();
        checkLocalPhaseCoverage();
        checkTransformedAP();
        checkSquareCoverage();
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
