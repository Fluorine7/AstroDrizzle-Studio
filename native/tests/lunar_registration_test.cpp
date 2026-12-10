#include "lunar_registration.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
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
} // namespace

int main() {
    try {
        testLocalFitAndRejectedFrames();
        testFlatSurface();
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
