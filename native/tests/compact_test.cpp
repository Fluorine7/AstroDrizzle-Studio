#include "compact.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>

namespace {
void check(bool condition, const char *message) {
    if (!condition)
        throw std::runtime_error(message);
}
void testCrossingStation() {
    // A structured moving source crosses a stationary, brighter background object.
    // Golden values were measured with the Python v1.3.18 extraction/align/drizzle entry points.
    astro::Sequence data;
    data.sensor = {220, 84};
    data.rawMax = 4095;
    for (int k = 0; k < 9; k++) {
        astro::Frame frame;
        frame.seconds = k / 120.;
        frame.raw.create(data.sensor, CV_16U);
        for (int y = 0; y < data.sensor.height; y++)
            for (int x = 0; x < data.sensor.width; x++) {
                int sx = x - 24 - 21 * k, sy = y - 39 - k % 3;
                int value = 67 + (x * 11 + y * 7 + k * 3) % 9;
                if (std::abs(x - 110) < 7 && std::abs(y - 40) < 7)
                    value += 1800;
                if ((std::abs(sx) < 2 && std::abs(sy) < 12) || (std::abs(sy - 4) < 2 && std::abs(sx) < 10))
                    value += 1500 + k * 123 % 390;
                if ((sx + 6) * (sx + 6) + (sy + 5) * (sy + 5) < 11)
                    value += 700;
                frame.raw.at<uint16_t>(y, x) = static_cast<uint16_t>(value);
            }
        data.frames.push_back(std::move(frame));
    }
    astro::Settings settings;
    settings.pattern.clear();
    settings.mode = astro::Mode::Transit;
    settings.crop = 48;
    settings.keep = .60;
    astro::extractCompact(data, settings, {});
    const int masked[]{0, 0, 0, 818, 1638, 1105, 285, 0, 0};
    for (int k = 0; k < 9; k++) {
        auto &f = data.frames[k];
        check(f.included && f.background[0] == 71., "sensor photometry");
        check(cv::countNonZero(f.mask == 0) == masked[k], "stationary object mask");
        check(f.mask.datastart == data.frames.front().mask.datastart, "shared sensor mask for crops");
    }
    auto alignment = astro::alignCompact(data, settings, {});
    check(std::abs(alignment.shifts[4].x - 106.56527358) < 2.e-4, "masked crossing alignment");
    check(std::abs(alignment.scores[8] - .14019137) < 2.e-4, "visibility in later frames");
    auto image = astro::projectCompact(data, alignment, settings, {});
    check(image.used == 5 && std::abs(image.planes[0].at<float>(48, 48) - .42130086) < 2.e-5,
          "selected image");
    check(std::abs(cv::sum(image.weights[0])[0] - 66766.55931) < .2, "coverage weights");

    // A rejected first or middle frame must not change the remaining frames'
    // model or cause the result vectors to lose their original frame indices.
    data.frames[0].included = data.frames[4].included = false;
    auto filtered = data;
    filtered.frames.erase(filtered.frames.begin() + 4);
    filtered.frames.erase(filtered.frames.begin());
    auto expected = astro::alignCompact(filtered, settings, {});
    int detailCount = 0;
    auto actual = astro::alignCompact(data, settings, [&](int pct, const QString &) {
        if (pct == 86)
            ++detailCount;
    });
    check(detailCount == int(filtered.frames.size()), "excluded frames skipped in transit scoring");
    check(actual.shifts.size() == data.frames.size() && actual.alphas.size() == data.frames.size() &&
              actual.scores.size() == data.frames.size(),
          "alignment frame indices");
    size_t j = 0;
    for (size_t i = 0; i < data.frames.size(); ++i) {
        if (!data.frames[i].included) {
            check(actual.shifts[i] == data.frames[i].centroid && actual.scores[i] == 0, "skipped frame");
            continue;
        }
        check(cv::norm(expected.shifts[j] - actual.shifts[i]) < 1.e-8 &&
                  std::abs(expected.alphas[j] - actual.alphas[i]) < 1.e-8 &&
                  std::abs(expected.scores[j] - actual.scores[i]) < 1.e-8,
              "included frame alignment");
        ++j;
    }
}
void testTransitBayerBackground() {
    astro::Settings settings;
    settings.mode = astro::Mode::Transit;
    settings.keep = 1;
    for (const std::string pattern : {"RGGB", "GRBG", "GBRG", "BGGR"}) {
        settings.pattern = pattern;
        astro::Sequence data;
        data.sensor = {128, 64};
        data.rawMax = 255;
        astro::Alignment alignment;
        const int red = int(pattern.find('R'));
        const cv::Point hot(4 + red % 2, 4 + red / 2);
        for (int k = 0; k < 5; ++k) {
            astro::Frame frame;
            frame.raw = cv::Mat::zeros(data.sensor, CV_8U);
            for (int y = red / 2; y < data.sensor.height; y += 2)
                for (int x = red % 2; x < data.sensor.width; x += 2)
                    frame.raw.at<uchar>(y, x) = 2;
            frame.raw.at<uchar>(hot) = 255;
            const int x = 20 + 20 * k;
            frame.raw(cv::Rect(x - 4, 28, 9, 9)) += 100;
            data.frames.push_back(std::move(frame));
            alignment.shifts.emplace_back(x, 32);
            alignment.alphas.push_back(1);
            alignment.scores.push_back(1);
        }
        auto fresh = data;
        astro::extractCompact(data, settings, {});
        for (const auto &frame : data.frames) {
            check(frame.included && frame.background[0] == 2, "red site black level");
            check(frame.mask.data == data.frames.front().mask.data, "shared full-frame mask");
            check(frame.mask.at<uchar>(hot) == 0 && cv::countNonZero(frame.mask == 0) == 1,
                  "only isolated hot pixel rejected");
        }
        auto image = astro::projectCompact(data, alignment, settings, {});
        check(image.used == 5 && image.planes.size() == 3, "Bayer transit projection");
        for (int c = 0; c < 3; ++c) {
            double peak;
            cv::minMaxLoc(image.planes[c], nullptr, &peak);
            check(std::abs(peak - 100. / 255.) < 1.e-5, "all channels retain the moving target");
        }
        auto smooth = settings;
        smooth.smoothChroma = true;
        smooth.epochOffset = 1e-6;
        auto active = astro::projectCompact(data, alignment, smooth, {});
        check(active.chromaSmoothed && active.selectedFrames == std::vector<int>{0, 1, 2, 3, 4} &&
                  active.projectionAngles == std::vector<double>(5, 0.),
              "Compact output diagnostics must reflect executed settings");
        smooth.mode = astro::Mode::Planet;
        smooth.preserveDetail = true;
        smooth.keep = .6;
        smooth.epochOffset = .1;
        auto skipped = astro::projectCompact(data, alignment, smooth, {});
        check(!skipped.chromaSmoothed && !skipped.detailFrames && skipped.selectedFrames.size() == 3 &&
                  skipped.projectionAngles == std::vector<double>(5, .1), "Planet reported transit-only processing");
        settings.pattern = pattern[0] == 'G' ? "BGGR" : "GRBG";
        astro::extractCompact(fresh, settings, {});
        check(astro::updateScanPattern(data, settings), "Changing Bayer pattern discarded transit crops");
        for (size_t k = 0; k < data.frames.size(); ++k) {
            const auto &a = data.frames[k], &b = fresh.frames[k];
            check(a.background == b.background && a.lap == b.lap && a.flux == b.flux &&
                      a.centroid == b.centroid && a.included == b.included,
                  "Transit CFA remapping differs from fresh extraction");
        }
        settings.pattern.clear();
        check(!astro::updateScanPattern(data, settings), "Reused a Bayer detection mask for mono");
    }
}
void testMissingChannel() {
    astro::Settings settings;
    settings.mode = astro::Mode::Transit;
    settings.pattern = "RGGB";
    astro::Sequence data;
    data.sensor = {16, 16};
    data.frames.resize(1);
    auto &frame = data.frames.front();
    frame.raw = cv::Mat(data.sensor, CV_8U, cv::Scalar(50));
    frame.mask.create(data.sensor, CV_8U);
    astro::Alignment alignment;
    alignment.shifts.emplace_back(8, 8);
    alignment.alphas.push_back(1);
    alignment.scores.push_back(1);
    for (char missing : std::string("RGB")) {
        for (int y = 0; y < data.sensor.height; ++y)
            for (int x = 0; x < data.sensor.width; ++x)
                frame.mask.at<uchar>(y, x) = settings.pattern[2 * (y % 2) + x % 2] == missing ? 0 : 255;
        bool rejected = false;
        try {
            astro::projectCompact(data, alignment, settings, {});
        } catch (const std::runtime_error &error) {
            rejected = error.what()[0] == missing;
        }
        check(rejected, "missing color coverage must report the channel");
    }
}
void testKnownMotion(bool transit) {
    using astro::Point;
    const Point moves[] = {{-2.2, 1.7},  {.45, -.2}, {3.3, 1.18}, {-.7, -2.4},
                           {2.03, 2.75}, {1.7, -.3}, {-.63, .96}, {-1.2, -.18}};
    const Point glow[] = {{-14, 11}, {7, -4}, {14, -2}, {-6, -12}, {13, 11}, {0, -16}, {-5, 10}, {1, 8}};
    astro::Sequence data;
    data.sensor = {128, 128};
    data.rawMax = transit ? 255 : 65535;
    astro::Settings s;
    s.mode = transit ? astro::Mode::Transit : astro::Mode::Planet;
    s.pattern = "RGGB";
    cv::RNG rng(transit ? 64 : 77);
    std::vector<Point> motion;
    const int n = transit ? 8 : 32;
    auto square = [](double x) { return x * x; };
    for (int k = 0; k < n; ++k) {
        Point d;
        if (transit)
            d = moves[k];
        else {
            d.x = rng.uniform(-1.6, 1.6);
            d.y = rng.uniform(-1.6, 1.6);
        }
        motion.push_back(d);
        auto &f = data.frames.emplace_back();
        f.centroid = d + Point(64, 64);
        f.raw.create(data.sensor, transit ? CV_8U : CV_16U);
        if (transit)
            f.background = {17, 20, 20, 13};
        else
            f.background.fill(.02 * 65535);
        for (int row = 0; row < 128; ++row) {
            for (int col = 0; col < 128; ++col) {
                const double x = col - 64 - d.x, y = row - 64 - d.y;
                const int site = (row % 2) * 2 + col % 2;
                if (transit) {
                    const double object = 1.2 * std::exp(-square(x / 2.3) - square(y / 21)) +
                                          .60 * std::exp(-square((x - 6) / 14) - square((y + 21) / 2.7)) +
                                          .44 * std::exp(-square((x + 4) / 12) - square((y - 4) / 3.5)) +
                                          .31 * std::exp(-square((x - 7) / 12) - square((y - 22) / 2.4));
                    const double halo =
                        .2 * std::exp(-square((x - glow[k].x) / 18) - square((y - glow[k].y) / 21));
                    const auto value = cv::saturate_cast<uchar>(
                        255 * ((.65 + .1 * k) * object + halo + .08 + rng.gaussian(.008)));
                    auto &raw = f.raw.at<uchar>(row, col);
                    raw = cv::saturate_cast<uchar>(value * (site == 0 ? .84 : site == 3 ? .67 : 1.));
                    f.flux += std::max(0, int(raw) - 17);
                } else {
                    const double r = std::hypot(x / 12, y / 11);
                    const double disc = .36 * (1 - std::tanh((r - 1) * 6)) * (1 + .16 * std::cos(.55 * y));
                    const double ring = .52 * std::exp(-square((std::hypot(x / 1.35, y / .5) - 17) / 1.8));
                    const double moon = .28 * std::exp(-(square(x - 44 + .25 * k) + square(y + 36)) / 5);
                    auto &raw = f.raw.at<uint16_t>(row, col);
                    const double gain = site == 0 ? .95 : site == 3 ? .8 : 1.;
                    raw = cv::saturate_cast<uint16_t>(
                        65535 * (gain * (disc + ring + moon) + .02 + rng.gaussian(.002)));
                    f.flux += std::max(0., raw - .02 * 65535);
                }
            }
        }
    }
    const auto alignment = astro::alignCompact(data, s, {});
    std::vector<double> dx, dy;
    for (int k = 0; k < n; ++k) {
        dx.push_back(alignment.shifts[k].x - motion[k].x);
        dy.push_back(alignment.shifts[k].y - motion[k].y);
    }
    auto median = [](std::vector<double> v) {
        std::sort(v.begin(), v.end());
        return (v[v.size() / 2] + v[v.size() / 2 - 1]) * .5;
    };
    const Point center(median(dx), median(dy));
    double peak = 0, sum = 0;
    for (int k = 0; k < n; ++k) {
        const double error = cv::norm(Point(dx[k], dy[k]) - center);
        peak = std::max(peak, error);
        sum += error * error;
    }
    std::cout << (transit ? "Transit" : "Planet") << " RMS " << std::sqrt(sum / n) << " max " << peak << '\n';
    check(transit ? peak < .12 : std::sqrt(sum / n) < .06 && peak < .16,
          "Subpixel alignment failed under changing foreground/background brightness");
    if (transit) {
        s.keep = 1.;
        const auto base = astro::projectCompact(data, alignment, s, {});
        s.preserveDetail = true;
        const auto detail = astro::projectCompact(data, alignment, s, {});
        check(detail.detailFrames == 6, "Missing independent transit detail groups");
        for (int c = 0; c < 3; ++c)
            check(cv::checkRange(detail.planes[c]) &&
                      cv::norm(detail.weights[c], base.weights[c], cv::NORM_INF) == 0,
                  "Transit detail fusion changed coverage");
    }
}

void testLargePlanet() {
    for (int radius : {104, 144, 165}) {
        astro::Sequence seq;
        seq.sensor = {512, 512};
        seq.rawMax = 4095;
        for (int k = 0; k < 13; ++k) {
            auto &f = seq.frames.emplace_back();
            f.raw = cv::Mat(seq.sensor, CV_16U, cv::Scalar(70 + k));
            if (k == 7)
                continue; // A real dropout must still be rejected.
            for (int y = 0; y < 512; ++y)
                for (int x = 0; x < 512; ++x) {
                    int dx = x - 256 - k % 3, dy = y - 256;
                    double r2 = double(dx * dx + dy * dy) / (radius * radius);
                    if (r2 <= 1.)
                        f.raw.at<uint16_t>(y, x) += uint16_t(2000 + 40 * (1 - r2));
                }
        }
        astro::Settings s;
        s.pattern.clear();
        s.mode = astro::Mode::Planet;
        astro::extractCompact(seq, s, {});
        for (int k = 0; k < 13; ++k) {
            const auto &f = seq.frames[k];
            check(f.included == (k != 7), "Large disk mistaken for sky or blank exposure accepted");
            if (f.included)
                check(cv::norm(f.centroid - astro::Point(256 + k % 3, 256)) < 3, "Lost planet center");
        }
    }
}

void testLostGuide() {
    astro::Sequence seq;
    seq.sensor = {256, 160};
    seq.rawMax = 4095;
    for (int k = 0; k < 15; ++k) {
        auto &f = seq.frames.emplace_back();
        f.raw = cv::Mat(seq.sensor, CV_16U, cv::Scalar(55));
        const int cx = k == 7 ? 157 : 120 + k % 3;
        if (k == 8)
            continue;
        for (int y = 0; y < f.raw.rows; ++y)
            for (int x = 0; x < f.raw.cols; ++x) {
                const double r = std::hypot(x - cx, (y - 80) * 1.15);
                f.raw.at<uint16_t>(y, x) += uint16_t(900 * (1. - std::tanh((r - 9) * .7)));
            }
        f.raw(cv::Rect(202, 40, 4, 4)).setTo(4095);
    }
    astro::Settings s;
    s.pattern.clear();
    s.mode = astro::Mode::Planet;
    s.crop = 64;
    astro::extractCompact(seq, s, {});
    check(seq.frames[7].included && std::abs(seq.frames[7].centroid.x - 157) < 1 && !seq.frames[8].included &&
              !seq.frames[8].rejection.isEmpty() && seq.frames[9].included &&
              std::abs(seq.frames[9].centroid.x - 120) < 1,
          "Failed to recover the planet after a jump and blank exposure");
}

void testTimestampPreview() {
    astro::Frame frame;
    frame.raw = cv::Mat(128, 400, CV_16U, cv::Scalar(100));
    frame.raw(cv::Rect(0, 0, 80, 12)).setTo(0);
    for (int x = 3; x < 78; x += 7)
        frame.raw(cv::Rect(x, 4, 3, 7)).setTo(4095);
    frame.raw(cv::Rect(270, 68, 8, 8)).setTo(1200);
    auto view = astro::planetPreview(frame, 4095);
    check(view.width == 192 && view.x % 2 == 0 && view.contains(cv::Point(270, 68)) &&
              !view.contains(cv::Point(20, 8)),
          "timestamp preview");
}
} // namespace
int main() {
    try {
        testCrossingStation();
        testTransitBayerBackground();
        testMissingChannel();
        testTimestampPreview();
        testKnownMotion(false);
        testKnownMotion(true);
        testLostGuide();
        testLargePlanet();
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
